# Command line: docker build --target cli .
FROM python:3.13-slim AS cli
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install .
COPY examples ./examples
RUN useradd --create-home --uid 1000 app && mkdir /data && chown app /data
USER app
WORKDIR /data
ENTRYPOINT ["eta-predictor"]
CMD ["--help"]

# Desktop application, shown in the browser through noVNC.
FROM cli AS gui
USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
        fonts-dejavu-core libasound2 libdbus-1-3 libegl1 libfontconfig1 libgl1 \
        libglib2.0-0 libnss3 libxcb-cursor0 libxcb-icccm4 libxcb-image0 \
        libxcb-keysyms1 libxcb-randr0 libxcb-render-util0 libxcb-shape0 \
        libxcb-xinerama0 libxcomposite1 libxdamage1 libxkbcommon-x11-0 \
        libxkbfile1 libxrandr2 libxtst6 \
        novnc openbox websockify x11vnc xvfb \
    && rm -rf /var/lib/apt/lists/*
RUN pip install "/app[gui]"
COPY docker/start-gui.sh /usr/local/bin/start-gui
RUN chmod +x /usr/local/bin/start-gui
# Chromium's own sandbox is not available inside an unprivileged container.
ENV DISPLAY=:0 QTWEBENGINE_DISABLE_SANDBOX=1
USER app
EXPOSE 6080
ENTRYPOINT ["start-gui"]
CMD []
