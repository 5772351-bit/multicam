// multicam.cpp - перегляд до 6 камер у сітці (Raspberry Pi 5 / Linux / Windows).
//
// Джерела:
//   test            синтетична камера
//   test:drop       синтетична камера, що періодично "відвалюється"
//   /dev/videoN     USB-камера або v4l2loopback (Linux)
//   file:шлях.mp4   відеофайл по колу
//   gst:<pipeline>  GStreamer-конвеєр (для CSI-камер Pi, див. README у відповіді)
//   dahua:IP[:порт][/main]  камера Dahua (за замовчуванням додатковий потік sub,
//                   логін/пароль беруться зі змінних DAHUA_USER і DAHUA_PASS)
//   rtsp://...      довільна RTSP-адреса
//   0, 1, 2 ...     індекс камери (зручно на Windows)
//
// Збірка:  g++ -O2 -std=c++17 multicam.cpp -o multicam $(pkg-config --cflags --libs opencv4) -pthread
//
// Приклади:
//   ./multicam --virtual 6
//   ./multicam --sources test test test test:drop test test
//   ./multicam --virtual 6 --headless --duration 5 --snapshot grid.jpg

#include <opencv2/opencv.hpp>

#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

struct Options {
    std::vector<std::string> sources;
    int width = 640, height = 480, fps = 15;
    int tileWidth = 480, cols = 3;
    bool headless = false;
    double duration = 0;
    std::string snapshot;
    std::string configFile;
};

// ---- допоміжні функції для RTSP / Dahua --------------------------------------
// У плитці показуємо лише хост, без логіна і пароля
static std::string displayName(const std::string& spec) {
    if (spec.rfind("rtsp://", 0) == 0) {
        size_t at = spec.find('@');
        size_t start = (at == std::string::npos) ? 7 : at + 1;
        size_t end = spec.find_first_of("/?", start);
        return "rtsp " + spec.substr(start, end == std::string::npos ? std::string::npos : end - start);
    }
    return spec;
}

static std::string urlEncode(const std::string& s) {
    static const char* hex = "0123456789ABCDEF";
    std::string out;
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') out += (char)c;
        else { out += '%'; out += hex[c >> 4]; out += hex[c & 15]; }
    }
    return out;
}

// dahua:192.168.88.21[:554][/main|/sub] -> повна RTSP-адреса
static std::string dahuaUrl(const std::string& spec) {
    const char* user = std::getenv("DAHUA_USER");
    const char* pass = std::getenv("DAHUA_PASS");
    if (!user || !pass)
        throw std::runtime_error("Задайте змінні середовища DAHUA_USER і DAHUA_PASS (логін і пароль камер)");
    std::string rest = spec.substr(6);  // після "dahua:"
    int subtype = 1;                    // 1 = додатковий потік (легкий), 0 = основний
    size_t slash = rest.find('/');
    if (slash != std::string::npos) {
        std::string st = rest.substr(slash + 1);
        if (st == "main") subtype = 0;
        else if (st != "sub") throw std::runtime_error("Невідомий потік у '" + spec + "' (допустимо /main або /sub)");
        rest = rest.substr(0, slash);
    }
    std::string host = rest, port = "554";
    size_t colon = rest.find(':');
    if (colon != std::string::npos) { host = rest.substr(0, colon); port = rest.substr(colon + 1); }
    return "rtsp://" + urlEncode(user) + ":" + urlEncode(pass) + "@" + host + ":" + port +
           "/cam/realmonitor?channel=1&subtype=" + std::to_string(subtype);
}

class Camera {
public:
    Camera(std::string name, std::string spec, const Options& o)
        : name_(std::move(name)), spec_(std::move(spec)), w_(o.width), h_(o.height), fps_(o.fps) {}
    virtual ~Camera() { stop(); }

    void start() { thread_ = std::thread(&Camera::loop, this); }
    void stop() {
        stop_ = true;
        if (thread_.joinable()) thread_.join();
    }

    bool get(cv::Mat& out) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (frame_.empty()) return false;
        frame_.copyTo(out);
        return true;
    }
    const std::string& name() const { return name_; }
    const std::string& spec() const { return spec_; }
    double fps() const { return measuredFps_; }
    int reconnects() const { return reconnects_; }

protected:
    virtual bool open() = 0;
    virtual bool read(cv::Mat& f) = 0;
    virtual void close() {}

    std::string name_, spec_;
    int w_, h_, fps_;

private:
    void loop() {
        bool connected = false;
        int frames = 0;
        auto t0 = Clock::now();
        cv::Mat f;
        while (!stop_) {
            if (!connected) {
                try { connected = open(); } catch (...) { connected = false; }
                if (!connected) { std::this_thread::sleep_for(1s); continue; }
                frames = 0; t0 = Clock::now();
            }
            bool ok = false;
            try { ok = read(f) && !f.empty(); } catch (...) { ok = false; }
            if (!ok) {
                connected = false;
                ++reconnects_;
                close();
                { std::lock_guard<std::mutex> lk(mtx_); frame_.release(); }
                measuredFps_ = 0;
                std::this_thread::sleep_for(500ms);
                continue;
            }
            { std::lock_guard<std::mutex> lk(mtx_); f.copyTo(frame_); }
            ++frames;
            double dt = std::chrono::duration<double>(Clock::now() - t0).count();
            if (dt >= 1.0) { measuredFps_ = frames / dt; frames = 0; t0 = Clock::now(); }
        }
        close();
    }

    std::mutex mtx_;
    cv::Mat frame_;
    std::atomic<bool> stop_{false};
    std::atomic<double> measuredFps_{0};
    std::atomic<int> reconnects_{0};
    std::thread thread_;
};

// --- синтетична камера ---------------------------------------------------
class SyntheticCamera : public Camera {
public:
    SyntheticCamera(std::string name, std::string spec, const Options& o, bool drop, int idx)
        : Camera(std::move(name), std::move(spec), o), drop_(drop), seed_(idx * 37 + 11) {}

protected:
    bool open() override {
        started_ = Clock::now();
        next_ = Clock::now();
        return true;
    }
    bool read(cv::Mat& img) override {
        if (drop_ && std::chrono::duration<double>(Clock::now() - started_).count() > 6.0)
            return false;  // емуляція обриву кабелю
        next_ += std::chrono::microseconds(1000000 / fps_);
        std::this_thread::sleep_until(next_);
        ++n_;
        img.create(h_, w_, CV_8UC3);
        img.setTo(cv::Scalar((seed_ * 3) % 60 + 20, (seed_ * 7) % 60 + 20, (seed_ * 11) % 60 + 20));
        double t = double(n_) / fps_;
        int x = int((std::sin(t * 1.3 + seed_) * 0.4 + 0.5) * (w_ - 80));
        int y = int((std::cos(t * 0.9 + seed_) * 0.4 + 0.5) * (h_ - 80));
        cv::rectangle(img, {x, y, 80, 80}, cv::Scalar(0, 200, 255), cv::FILLED);
        cv::putText(img, "SIM " + name_, {10, h_ - 15}, cv::FONT_HERSHEY_SIMPLEX, 0.8, {255, 255, 255}, 2);
        cv::putText(img, "frame " + std::to_string(n_), {10, h_ - 45}, cv::FONT_HERSHEY_SIMPLEX, 0.6, {200, 200, 200}, 1);
        return true;
    }

private:
    bool drop_;
    int seed_;
    long n_ = 0;
    Clock::time_point started_, next_;
};

// --- реальна камера (V4L2 / індекс / GStreamer) ----------------------------
class CaptureCamera : public Camera {
public:
    using Camera::Camera;

protected:
    bool open() override {
        if (spec_.rfind("rtsp://", 0) == 0) {
            // таймаути, щоб обрив камери не вішав потік назавжди
            std::vector<int> params = {cv::CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                                       cv::CAP_PROP_READ_TIMEOUT_MSEC, 5000};
            cap_.open(spec_, cv::CAP_FFMPEG, params);
        } else if (spec_.rfind("gst:", 0) == 0) {
            cap_.open(spec_.substr(4), cv::CAP_GSTREAMER);
        } else if (!spec_.empty() && std::isdigit((unsigned char)spec_[0])) {
            cap_.open(std::stoi(spec_));
            setProps();
        } else {
#ifdef __linux__
            cap_.open(spec_, cv::CAP_V4L2);
#else
            cap_.open(spec_);
#endif
            setProps();
        }
        return cap_.isOpened();
    }
    bool read(cv::Mat& f) override { return cap_.read(f); }
    void close() override { cap_.release(); }

private:
    void setProps() {
        // MJPG критичний для 6 USB-камер: YUYV швидко забиває смугу USB
        cap_.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
        cap_.set(cv::CAP_PROP_FRAME_WIDTH, w_);
        cap_.set(cv::CAP_PROP_FRAME_HEIGHT, h_);
        cap_.set(cv::CAP_PROP_FPS, fps_);
        cap_.set(cv::CAP_PROP_BUFFERSIZE, 1);
    }
    cv::VideoCapture cap_;
};

// --- відеофайл по колу --------------------------------------------------------
class FileCamera : public Camera {
public:
    using Camera::Camera;

protected:
    bool open() override {
        cap_.open(spec_.substr(5));
        next_ = Clock::now();
        return cap_.isOpened();
    }
    bool read(cv::Mat& out) override {
        cv::Mat f;
        if (!cap_.read(f)) {
            cap_.set(cv::CAP_PROP_POS_FRAMES, 0);
            if (!cap_.read(f)) return false;
        }
        next_ += std::chrono::microseconds(1000000 / fps_);
        std::this_thread::sleep_until(next_);
        cv::resize(f, out, {w_, h_});
        return true;
    }
    void close() override { cap_.release(); }

private:
    cv::VideoCapture cap_;
    Clock::time_point next_;
};

static std::unique_ptr<Camera> makeCamera(int idx, const std::string& spec, const Options& o) {
    std::string name = "CAM" + std::to_string(idx);
    if (spec == "test") return std::make_unique<SyntheticCamera>(name, spec, o, false, idx);
    if (spec == "test:drop") return std::make_unique<SyntheticCamera>(name, spec, o, true, idx);
    if (spec.rfind("file:", 0) == 0) return std::make_unique<FileCamera>(name, spec, o);
    if (spec.rfind("dahua:", 0) == 0) return std::make_unique<CaptureCamera>(name, dahuaUrl(spec), o);
    return std::make_unique<CaptureCamera>(name, spec, o);
}

static cv::Mat buildGrid(std::vector<std::unique_ptr<Camera>>& cams, int tw, int th, int cols) {
    std::vector<cv::Mat> tiles;
    for (auto& c : cams) {
        cv::Mat frame, tile;
        std::string status;
        cv::Scalar color;
        if (!c->get(frame)) {
            tile = cv::Mat::zeros(th, tw, CV_8UC3);
            cv::putText(tile, "NO SIGNAL", {tw / 2 - 80, th / 2}, cv::FONT_HERSHEY_SIMPLEX, 0.9, {0, 0, 255}, 2);
            status = c->name() + " OFFLINE (reconnects: " + std::to_string(c->reconnects()) + ")";
            color = {0, 0, 255};
        } else {
            cv::resize(frame, tile, {tw, th});
            char buf[64];
            std::snprintf(buf, sizeof buf, "%4.1f fps", c->fps());
            status = c->name() + " " + buf + " [" + displayName(c->spec()) + "]";
            color = {0, 255, 0};
        }
        cv::rectangle(tile, {0, 0, tw, 24}, cv::Scalar(0, 0, 0), cv::FILLED);
        cv::putText(tile, status, {6, 17}, cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1);
        cv::rectangle(tile, {0, 0, tw - 1, th - 1}, cv::Scalar(80, 80, 80), 1);
        tiles.push_back(tile);
    }
    std::vector<cv::Mat> rows;
    for (size_t i = 0; i < tiles.size(); i += cols) {
        std::vector<cv::Mat> row(tiles.begin() + i, tiles.begin() + std::min(tiles.size(), i + cols));
        while ((int)row.size() < cols) row.push_back(cv::Mat::zeros(th, tw, CV_8UC3));
        cv::Mat r;
        cv::hconcat(row, r);
        rows.push_back(r);
    }
    cv::Mat grid;
    cv::vconcat(rows, grid);
    return grid;
}

static bool parseArgs(int argc, char** argv, Options& o) {
    int virt = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--sources") {
            while (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) o.sources.push_back(argv[++i]);
        } else if (a == "--virtual") virt = std::stoi(next());
        else if (a == "--width") o.width = std::stoi(next());
        else if (a == "--height") o.height = std::stoi(next());
        else if (a == "--fps") o.fps = std::stoi(next());
        else if (a == "--tile-width") o.tileWidth = std::stoi(next());
        else if (a == "--cols") o.cols = std::stoi(next());
        else if (a == "--headless") o.headless = true;
        else if (a == "--duration") o.duration = std::stod(next());
        else if (a == "--snapshot") o.snapshot = next();
        else if (a == "--config") o.configFile = next();
        else { std::cerr << "Невідомий параметр: " << a << "\n"; return false; }
    }
    if (!o.configFile.empty()) {  // файл: по одному джерелу в рядку, # - коментар
        std::ifstream in(o.configFile);
        if (!in) { std::cerr << "Не вдалося відкрити " << o.configFile << "\n"; return false; }
        std::string line;
        while (std::getline(in, line)) {
            size_t b = line.find_first_not_of(" \t\r"), e = line.find_last_not_of(" \t\r");
            if (b == std::string::npos || line[b] == '#') continue;
            o.sources.push_back(line.substr(b, e - b + 1));
        }
    }
    if (virt > 0) o.sources.assign(virt, "test");
    if (o.sources.empty()) { std::cerr << "Вкажіть --sources або --virtual N\n"; return false; }
    return true;
}

int main(int argc, char** argv) {
    // RTSP через TCP: стабільніше за UDP у завантаженій мережі
#ifdef _WIN32
    _putenv_s("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|fflags;nobuffer|analyzeduration;500000|probesize;500000");
#else
    setenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|fflags;nobuffer|analyzeduration;500000|probesize;500000", 0);
#endif
    Options o;
    if (!parseArgs(argc, argv, o)) return 1;

    int th = o.tileWidth * o.height / o.width;
    std::vector<std::unique_ptr<Camera>> cams;
    try {
        for (size_t i = 0; i < o.sources.size(); ++i) cams.push_back(makeCamera((int)i, o.sources[i], o));
    } catch (const std::exception& e) {
        std::cerr << "Помилка: " << e.what() << "\n";
        return 1;
    }
    for (auto& c : cams) c->start();

    auto start = Clock::now(), lastPrint = start;
    cv::Mat grid;
    while (true) {
        grid = buildGrid(cams, o.tileWidth, th, o.cols);
        if (!o.headless) {
            cv::imshow("multicam (q = exit)", grid);
            int k = cv::waitKey(1) & 0xFF;
            if (k == 'q' || k == 27) break;
        } else {
            std::this_thread::sleep_for(50ms);
        }
        auto now = Clock::now();
        if (o.headless && now - lastPrint > 1s) {
            lastPrint = now;
            cv::Mat tmp;
            for (auto& c : cams) {
                if (c->get(tmp)) std::printf("%s:%.1ffps  ", c->name().c_str(), c->fps());
                else std::printf("%s:OFFLINE  ", c->name().c_str());
            }
            std::printf("\n");
            std::fflush(stdout);
        }
        if (o.duration > 0 && std::chrono::duration<double>(now - start).count() >= o.duration) break;
    }
    if (!o.snapshot.empty() && !grid.empty()) {
        cv::imwrite(o.snapshot, grid);
        std::cout << "Збережено: " << o.snapshot << "\n";
    }
    for (auto& c : cams) c->stop();
    if (!o.headless) cv::destroyAllWindows();
    return 0;
}
