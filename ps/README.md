# ps · the networks on two Cortex-A9 cores

| file | content |
|---|---|
| `engine.h`, `engine.cpp` | the engine: layers row by row, two threads, three versions of the inner loops |
| `plain.inc` | the loops as in a textbook; compiled twice, once without and once with the compiler's vectorisation |
| `kernels.h` | the inner loops in NEON intrinsics |
| `frame.h` | from a frame of the camera to the picture of a network: cutting out a digit or a garment, levelling, scaling |
| `capi.cpp` | the interface for Python (`camnet/engine.py` compiles and loads it) |
| `main.cpp` | a program without Python, for QEMU and for `perf` |
| `profile/a9model.py` | the model of the Cortex-A9 pipeline |
| `profile/tbcount.c` | plugin for QEMU: how often does every block of instructions run, and what do the two data caches miss? |
| `profile/python_versions.py` | the loop nest in Python and in NumPy, for counting instructions |

On a PC the same source compiles without NEON: portable loops take the place of the kernels and give the same numbers. For browsers it becomes WebAssembly, with inner loops of its own ([`web/`](../web/README.md)). How the engine works: [chapter 6](../docs/06-processor.md).

```bash
python sim/test_ps.py                  # all versions, PC and ARM
python experiments/ps_profile.py       # the times of chapter 6
```

The second script needs an ARM cross-compiler, a QEMU with plugins and the compiled plugin. For the Python and NumPy rows it also needs a folder with an ARM system that has Python and NumPy:

```bash
sudo apt-get install -y g++-arm-linux-gnueabihf libglib2.0-dev ninja-build
git clone --depth 1 --branch v8.2.2 https://github.com/qemu/qemu && (cd qemu && ./configure --target-list=arm-linux-user --enable-plugins && make -j2)
mkdir -p build/ps && gcc -O2 -fPIC -shared -Iqemu/include/qemu $(pkg-config --cflags glib-2.0) ps/profile/tbcount.c -o build/ps/libtbcount.so
export QEMU_ARM=$PWD/qemu/build/qemu-arm ARM_ROOT=/path/to/arm/system
```
