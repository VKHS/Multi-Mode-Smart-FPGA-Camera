<h1 align="center">多模式智能 FPGA 相机</h1>

<p align="center"><b>PYNQ-Z2 上的一个电路，运行一整族神经网络。</b><br>
每一张图片都可以重新选择“快”或“准”，切换时不需要向芯片加载任何东西。</p>

<p align="center">
<a href="https://vkhs.github.io/Multi-Mode-Smart-FPGA-Camera/"><b>在浏览器里试用</b></a> &nbsp;&nbsp;|&nbsp;&nbsp;
<a href="docs/17-your-classes.md"><b>教它认识你自己的物品</b></a> &nbsp;&nbsp;|&nbsp;&nbsp;
<a href="docs/README.md"><b>阅读十七章教程（英文）</b></a> &nbsp;&nbsp;|&nbsp;&nbsp;
<a href="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/releases/latest"><b>下载开发板文件</b></a>
</p>

<p align="center"><a href="https://vkhs.github.io/Multi-Mode-Smart-FPGA-Camera/"><img src="figures/page.gif" width="100%" alt="浏览器页面：手写一个数字，芯片逐层点亮，小网络给出答案；遇到困难的图片时，再由大网络判断。"></a></p>

<p align="center"><a href="README.md">English</a> | <b>简体中文</b></p>

面向实时视觉的可配置量化 CNN，从零讲解，并实现了两遍：先完全在 PYNQ-Z2 的处理器（PS）上运行，再用可编程逻辑（PL）实现。这个仓库有哪些少见的内容：

* **完整的过程，一步一步。** 十七章文档和五个 notebook，从 Python 循环讲到每个时钟 304 次乘法，一直讲到比特流文件里的每一位。文中的每个数字都由仓库里的脚本生成。
* **切换模式零代价。** 每张图片自带一段由七八条命令组成的程序。下一张图片可以使用另一个宽度、另一种输入分辨率的网络，不多等一个时钟。
* **同一个比特流，识别你自己的类别。** 在[网页](https://vkhs.github.io/Multi-Mode-Smart-FPGA-Camera/#teach)上给它看几样东西，或者 [fork 本仓库并上传照片](docs/17-your-classes.md)。网络只是数据，电路保持不变。
* **不需要 Vivado。** [比特流](overlay/README.md)由开源工具 Yosys、nextpnr 和 Project X-Ray 生成，再读回成门级网表进行仿真。仓库里也有 Vivado 脚本。
* **没有开发板也能用。** 开发板上的程序可以在 PC 上的仿真芯片上运行，网页在浏览器中计算同样的整数。
* **三种策略可以比较**，使用同一个驱动：一个乘法器；一个大型计算引擎；每层一个电路，每秒 92,000 张图片。全部用 Verilog 编写，计算引擎另有 HLS C++ 版本。
* **每个结果都经过验证。** 所有版本计算相同的整数，逐个比较。人为植入的错误证明测试确实能发现问题，已知真值的[合成数据](docs/16-synthetic.md)则说明答案最好能有多好。

如果你已经有一个训练好的网络，只想为它生成专用电路，请看 [FINN](https://github.com/Xilinx/finn) 或 [hls4ml](https://github.com/fastmachinelearning/hls4ml)。本项目适合想看清、测量并修改每一个部分的人，也适合需要逐张图片切换网络的相机。

## 开始使用

**在浏览器里**（电脑或手机）：[写一个数字、打开一张照片，或者教它认识新东西](https://vkhs.github.io/Multi-Mode-Smart-FPGA-Camera/)。所有数据都留在你的设备上。

**在 PC 上**，使用仿真芯片（Ubuntu；也可以使用已经装好全部工具的 [GitHub Codespaces](https://codespaces.new/VKHS/Multi-Mode-Smart-FPGA-Camera)）：

```bash
git clone https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera smartcam && cd smartcam
pip install -r requirements.txt && sudo apt-get install -y g++ verilator
python pynq/smoke.py --simulate                            # 一切正常吗？不需要下载数据集
python pynq/camera.py --source demo:digits --simulate      # 实时相机：打开 http://localhost:8080
```

**在 PYNQ-Z2 上**，在 Jupyter 页面的终端里：

```bash
cd /home/xilinx/jupyter_notebooks
git clone https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera smartcam && cd smartcam
python3 pynq/smoke.py            # 一切正常吗？第一个失败的步骤会指出问题在哪一部分
python3 pynq/camera.py           # 接上 USB 摄像头，打开 http://<开发板地址>:8080
```

**识别你自己的物品**，每个类别一个照片文件夹：

```bash
python -m camnet.teach photos/ mine.npz         # 几秒钟：各层不变，只有分类器学习
python3 pynq/camera.py --network mine.npz       # 同一个比特流，你的类别；在 PC 上加 --simulate
```

<p align="center"><img src="figures/diagrams/overview.png" width="100%"></p>

## 结果一览

<!-- table:glance_zh -->
| 数据集 | 模式 | 准确率 | 两个 ARM 核心，NEON | 逻辑，100 MHz | 每秒图片数 |
|---|---|---:|---:|---:|---:|
| MNIST, 10 类 | `fast` | 98.6 % | 0.29–0.30 毫秒 | **0.03 毫秒** | 31,786 |
|  | `accurate` | 99.5 % | 1.5–1.6 毫秒 | **0.15 毫秒** | 6,857 |
| Fashion-MNIST, 10 类 | `fast` | 88.6 % | 0.29–0.30 毫秒 | **0.03 毫秒** | 31,786 |
|  | `accurate` | 92.4 % | 1.5–1.6 毫秒 | **0.15 毫秒** | 6,857 |
| CIFAR-10, 10 类 | `fast` | 81.3 % | 1.6–1.7 毫秒 | **0.16 毫秒** | 6,300 |
|  | `accurate` | 89.6 % | 8.3–12.0 毫秒 | **0.81 毫秒** | 1,228 |
| Tiny ImageNet, 200 类 | `fast` | 38.9 % | 3.1–4.1 毫秒 | **0.39 毫秒** | 2,574 |
|  | `accurate` | 47.8 % | 8.4–12.2 毫秒 | **1.03 毫秒** | 975 |
<!-- end -->

准确率是整数网络在完整测试集上的结果。时钟数来自 Verilog 的周期精确仿真，处理器时间来自执行真实机器码的 Cortex-A9 模型。编写时手边没有开发板：比特流已经读回成门级电路，并与驱动程序一起仿真，但还没有加载到真实芯片中。如果你有开发板，欢迎[告诉我们结果](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/issues/new?template=board-report.yml)。

## 章节

| | 章节（英文） | 回答的问题 |
|---|---|---|
| 1 | [任务](docs/01-task.md) | 智能相机要决定什么，测量什么？ |
| 2 | [PYNQ-Z2](docs/02-pynq-z2.md) | 芯片提供哪些资源，由此得到哪些预算？ |
| 3 | [网络与配置](docs/03-networks.md) | 网络计算什么，宽度、分辨率和剪枝会改变什么？ |
| 4 | [训练](docs/04-training.md) | 一组权重怎样服务十二个网络？ |
| 5 | [整数运算](docs/05-integers.md) | 所有版本共用哪种运算，两个乘积怎样放进一个 DSP？ |
| 6 | [处理器上的网络](docs/06-processor.md) | 从 Python 循环到 NEON，两个 Cortex-A9 核心能有多快？ |
| 7 | [逻辑设计的策略](docs/07-strategies.md) | 每一种并行各值多少？ |
| 8 | [多模式计算引擎](docs/08-engine.md) | 一个引擎怎样在各种形状的网络上都保持忙碌？ |
| 9 | [运行时的模式](docs/09-modes.md) | 切换模式的代价是多少，相机应该在什么时候切换？ |
| 10 | [每层一个电路](docs/10-streaming.md) | 相反的设计得到什么，失去什么？ |
| 11 | [系统](docs/11-system.md) | 摄像头、Python、DMA 和引擎怎样协同工作？ |
| 12 | [验证](docs/12-verification.md) | 怎样知道文件里的比特确实在计算这个网络？ |
| 13 | [结果](docs/13-results.md) | 从 MNIST 到 Tiny ImageNet 的准确率、速度和资源 |
| 14 | [在开发板上](docs/14-board.md) | 怎样运行？ |
| 15 | [冒烟测试、演示和更严格的检查](docs/15-tests.md) | 它现在能工作吗，能做什么，如果出错测试会发现吗？ |
| 16 | [合成数据](docs/16-synthetic.md) | 谁来检查参考模型，答案最好能有多好，各模式能承受什么干扰？ |
| 17 | [你自己的类别](docs/17-your-classes.md) | 同一个电路怎样学会识别别的东西？ |

## 参与

在开发板上运行过，教会了它新东西，或者发现了错误？[请告诉我们](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/issues/new/choose)。[CONTRIBUTING](CONTRIBUTING.md) 列出了八个适合入门的任务。如果这个项目对你有用，点一颗 star 可以帮助更多人找到它。

## 引用与许可证

Abdolvahab Khalili Sadaghiani, *Multi-Mode Smart FPGA Camera: Configurable Quantized CNN for Real-Time Vision*, Department of Electrical Engineering, Linköping University, 2026。BibTeX 见 GitHub 的 *Cite this repository* 按钮。

[MIT](LICENSE) 许可证。数据集归其所有者所有，见[参考资料](docs/references.md#datasets)。
