# References

## Networks and training

1. A. G. Howard, M. Zhu, B. Chen, D. Kalenichenko, W. Wang, T. Weyand, M. Andreetto, H. Adam, "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications", 2017. [arXiv:1704.04861](https://arxiv.org/abs/1704.04861).
   *Separable convolutions, width and resolution multipliers.*
2. J. Yu, L. Yang, N. Xu, J. Yang, T. Huang, "Slimmable Neural Networks", ICLR 2019. [arXiv:1812.08928](https://arxiv.org/abs/1812.08928). *One set of weights for several widths, one normalisation per width.*
3. J. Yu, T. Huang, "Universally Slimmable Networks and Improved Training Techniques", ICCV 2019. [doi:10.1109/ICCV.2019.00189](https://doi.org/10.1109/iccv.2019.00189). *The sandwich rule.*
4. G. Hinton, O. Vinyals, J. Dean, "Distilling the Knowledge in a Neural Network", 2015. [arXiv:1503.02531](https://arxiv.org/abs/1503.02531).
5. S. Ioffe, C. Szegedy, "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift", ICML 2015. [arXiv:1502.03167](https://arxiv.org/abs/1502.03167).
6. S. K. Esser, J. L. McKinstry, D. Bablani, R. Appuswamy, D. S. Modha, "Learned Step Size Quantization", ICLR 2020. [arXiv:1902.08153](https://arxiv.org/abs/1902.08153).
7. Y. Bengio, N. Léonard, A. Courville, "Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation", 2013. [arXiv:1308.3432](https://arxiv.org/abs/1308.3432). *The straight-through estimator.*
8. B. Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", CVPR 2018. [doi:10.1109/CVPR.2018.00286](https://doi.org/10.1109/cvpr.2018.00286). *Requantisation with integers.*
9. C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, Z. Wojna, "Rethinking the Inception Architecture for Computer Vision", CVPR 2016. [doi:10.1109/CVPR.2016.308](https://doi.org/10.1109/cvpr.2016.308). *Label smoothing.*
10. C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger, "On Calibration of Modern Neural Networks", ICML 2017. [arXiv:1706.04599](https://arxiv.org/abs/1706.04599). *Confidence against accuracy.*
11. X. Wang, Y. Luo, D. Crankshaw, A. Tumanov, F. Yu, J. E. Gonzalez, "IDK Cascades: Fast Deep Learning by Learning not to Overthink", UAI 2018. [arXiv:1706.00885](https://arxiv.org/abs/1706.00885).
12. S. Teerapittayanon, B. McDanel, H. T. Kung, "BranchyNet: Fast Inference via Early Exiting from Deep Neural Networks", ICPR 2016. [doi:10.1109/ICPR.2016.7900006](https://doi.org/10.1109/icpr.2016.7900006).

## Board, processor and logic

13. AMD University Program, [PYNQ-Z2](https://www.amd.com/en/corporate/university-program/aup-boards/pynq-z2.html): the board made by TUL. [PYNQ](http://www.pynq.io).
14. AMD, *Zynq-7000 SoC Technical Reference Manual*, [UG585](https://docs.amd.com/r/en-US/ug585-zynq-7000-SoC-TRM), and *Zynq-7000 SoC Data Sheet: Overview*, DS190.
15. AMD, *7 Series DSP48E1 Slice User Guide*, UG479, *7 Series FPGAs Memory Resources User Guide*, UG473, and *AXI DMA LogiCORE IP Product Guide*, PG021.
16. J. Haris, P. Gibson, J. Cano, N. Bohm Agostini, D. Kaeli, "SECDA: Efficient Hardware/Software Co-Design of FPGA-based DNN Accelerators for Edge Inference", SBAC-PAD 2021.
    [doi:10.1109/SBAC-PAD53543.2021.00015](https://doi.org/10.1109/sbac-pad53543.2021.00015). *TensorFlow Lite on the two cores of a PYNQ-Z1, with one and two threads.*
17. ARM, *Cortex-A9 NEON Media Processing Engine Technical Reference Manual*, [DDI 0409I](https://documentation-service.arm.com/static/5e8e176afd977155116a3c45), Chapter 3. *Issue slots and latencies of every NEON instruction.*
18. AMD, *System Performance Analysis*, UG1145, [Table 8](https://xilinx.github.io/Embedded-Design-Tutorials/docs/2020.2/build/html/docs/SPA-UG/docs/8-evaluating-memory-hierarchy-ACP.html). *Latency of linear reads on the Zynq-7000.*
19. AMD, [LMBench on the Zynq-7000](https://xilinx-wiki.atlassian.net/wiki/spaces/A/pages/18842516/Zynq-7000+AP+SoC+Benchmark+-+LMBench+Tech+Tip). *Latency with a stride of 128 bytes on the ZC702.*
20. B. Sultana et al., "VR-ZyCAP: A Versatile Resource-Level ICAP Controller for ZYNQ SoC", *Electronics* 10(8), 899, 2021. [doi:10.3390/electronics10080899](https://doi.org/10.3390/electronics10080899). *Throughput of the configuration ports of the Zynq-7000.*
    The controller behind it: K. Vipin, S. A. Fahmy, "ZyCAP: Efficient Partial Reconfiguration Management on the Xilinx Zynq", *IEEE Embedded Systems Letters* 6(3), 2014. [doi:10.1109/LES.2014.2314390](https://doi.org/10.1109/les.2014.2314390).

## Accelerators

21. Y. Umuroglu et al., "FINN: A Framework for Fast, Scalable Binarized Neural Network Inference", FPGA 2017. [doi:10.1145/3020078.3021744](https://doi.org/10.1145/3020078.3021744), and M. Blott et al., "FINN-R: An End-to-End Deep-Learning Framework for Fast Exploration
    of Quantized Neural Networks", *ACM TRETS* 11(3), 2018. [doi:10.1145/3242897](https://doi.org/10.1145/3242897). *One circuit per layer.*
22. J. Duarte et al., "Fast inference of deep neural networks in FPGAs for particle physics", *JINST* 13, P07027, 2018. [doi:10.1088/1748-0221/13/07/P07027](https://doi.org/10.1088/1748-0221/13/07/p07027). *hls4ml.*
23. J. Sommer, M. A. Özkan, O. Keszöcze, J. Teich, "DSP-Packing: Squeezing Low-precision Arithmetic into FPGA DSP Blocks", FPL 2022. [doi:10.1109/FPL57034.2022.00035](https://doi.org/10.1109/fpl57034.2022.00035). *A survey of packings, exact and approximate.*

## Datasets

24. **MNIST**: Y. LeCun, L. Bottou, Y. Bengio, P. Haffner, "Gradient-based learning applied to document recognition", *Proceedings of the IEEE* 86(11), 1998. [doi:10.1109/5.726791](https://doi.org/10.1109/5.726791).
25. **Fashion-MNIST**: H. Xiao, K. Rasul, R. Vollgraf, "Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms", 2017. [arXiv:1708.07747](https://arxiv.org/abs/1708.07747). MIT licence.
26. **CIFAR-10**: A. Krizhevsky, [*Learning Multiple Layers of Features from Tiny Images*](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf), technical report, University of Toronto, 2009.
27. **Tiny ImageNet**: course CS231n, Stanford University; 200 classes of J. Deng et al., "ImageNet: A large-scale hierarchical image database", CVPR 2009. [doi:10.1109/CVPR.2009.5206848](https://doi.org/10.1109/cvpr.2009.5206848).

28. **TrashNet**: G. Thung, M. Yang, [*Classification of Trash for Recyclability Status*](https://github.com/garythung/trashnet), CS 229, Stanford University, 2016. MIT licence. *Photos of waste, for the lessons of Chapter 17.*

The figures show a few pictures of these datasets for illustration; they belong to their owners. The cup of coffee is a photo by Rachel Michetti, CC0, from [scikit-image](https://scikit-image.org).

## Tools

[PyTorch](https://pytorch.org) 2.9 · [Verilator](https://www.veripool.org/verilator/) 5.020 · [Yosys](https://yosyshq.net/yosys/) 0.33 and [nextpnr](https://github.com/YosysHQ/nextpnr) (D. Shah et al., "Yosys+nextpnr: an Open Source Framework from Verilog to Bitstream for
Commercial FPGAs", FCCM 2019, [doi:10.1109/FCCM.2019.00010](https://doi.org/10.1109/fccm.2019.00010)) with the device data of [Project X-Ray](https://github.com/openXC7/prjxray-db) · [QEMU](https://www.qemu.org) 8.2 · GCC 13 for the host and the Cortex-A9 · Clang 18 for WebAssembly, with the C++ library of LLVM and [wasi-libc](https://github.com/WebAssembly/wasi-libc) · the typeface [B612](https://github.com/polarsys/b612).

---
[Contents](README.md)
