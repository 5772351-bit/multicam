#!/usr/bin/env bash
# Імітація N камер Dahua на 127.0.0.1 (порти 8551, 8552, ...).
# Потрібні: mediamtx (RTSP-сервер) у поточній папці або в PATH, та ffmpeg.
# Адреса кожної: rtsp://127.0.0.1:855N/cam/realmonitor?channel=1&subtype=1
N=${1:-6}
MTX=./mediamtx; command -v mediamtx >/dev/null && MTX=mediamtx
trap 'kill 0' EXIT
for i in $(seq 1 "$N"); do
  port=$((8550 + i))
  (
    MTX_RTSPADDRESS=":$port" MTX_PROTOCOLS=tcp MTX_RTMP=no MTX_HLS=no MTX_WEBRTC=no \
    MTX_SRT=no MTX_API=no MTX_METRICS=no MTX_PLAYBACK=no MTX_PPROF=no \
    MTX_LOGLEVEL=error $MTX mtx.yml &
    sleep 1
    while true; do
      ffmpeg -loglevel error -re -f lavfi -i "testsrc2=size=704x480:rate=15" \
        -c:v libx264 -preset ultrafast -tune zerolatency -pix_fmt yuv420p -g 15 \
        -rtsp_transport tcp -f rtsp "rtsp://127.0.0.1:${port}/cam/realmonitor"
      sleep 1
    done
  ) &
done
wait
