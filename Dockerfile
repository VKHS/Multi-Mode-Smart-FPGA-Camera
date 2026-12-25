# A machine with fixed versions of everything that the results need, except AMD's tools:
#
#   docker build -t smartcam .
#   docker run --rm -v "$PWD/data:/smartcam/data" smartcam mnist             reproduce.py mnist; the volume keeps the downloaded pictures
#   docker run --rm -it --entrypoint bash smartcam                           a shell
#
# Ubuntu 24.04 brings Python 3.12, g++ 13, Verilator 5.020, Icarus Verilog 12, Yosys 0.33 and QEMU 8.2.
FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends fonts-liberation g++ g++-arm-linux-gnueabihf git iverilog make python3 python3-pip qemu-user tcl verilator yosys \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /smartcam
COPY requirements.lock .
RUN pip install --break-system-packages --no-cache-dir -r requirements.lock
COPY . .
ENTRYPOINT ["python3", "reproduce.py"]
CMD ["mnist"]
