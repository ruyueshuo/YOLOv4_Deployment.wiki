# 利用 ncnn 部署自己的 Yolo v4 模型

这个项目将帮助你在darknet框架下创建自己数据集的Yolov4-tiny 检测模型（以反光工作服检测为例），并利用腾讯的ncnn框架在cpu上进行部署。

在开始这个项目之前，请先确保您对以下内容有所了解。

* Yolov4: https://arxiv.org/abs/2004.10934

* ncnn: https://github.com/Tencent/ncnn 

* Darknet: http://pjreddie.com/darknet/

## 0.配置环境

此项目使用的环境主要包含两部分：

* 训练：Ubuntu 18.04.5, CUDA Version: 10.1, Darknet A版, Nvidia 2080 ti 显卡.
* 部署：Ubuntu 18.04.5, Intel(R) Core(TM) i7-9700 CPU @ 3.00GHz, ncnn.

其中，Darknet 的配置参考[这里](https://github.com/AlexeyAB/darknet/blob/master/README.md), ncnn 的配置参考[这里](https://github.com/Tencent/ncnn)
    
* 由于我想在树梅派上运行，先用了一台电脑（Ubuntu18.04，Intel(R) Core(TM) i7-9700 CPU @ 3.00GHz)试试。
* 模型下载
```shell script
$ git clone https://github.com/Tencent/ncnn.git
$ cd ncnn
$ git submodule update --init
```
* 安装依赖项，需要注意的是，如果你需要使用GPU，那么你需要安装Vulkan，由于我的电脑并不需要所以省略了这一过程，具体信息可参照ncnn。
```shell script
sudo apt install build-essential git cmake libprotobuf-dev protobuf-compiler libvulkan-dev vulkan-utils libopencv-dev
```
* 编译，由于没有使用Vulkan，所以-DNCNN_VULKAN=OFF
```shell script
$ cd ncnn
$ mkdir -p build
$ cd build
build$ cmake -DCMAKE_BUILD_TYPE=Release -DNCNN_VULKAN=OFF -DNCNN_SYSTEM_GLSLANG=ON -DNCNN_BUILD_EXAMPLES=ON ..
build$ make -j$(nproc)
```

```   
# 如果编译过程中出现如下错误：
[ 44%] Preprocessing shader source convert_ycbcr.comp
[ 44%] Built target ncnn-generate-spirv
Makefile:127: recipe for target 'all' failed
make: *** [all] Error 2

# 解决方法：vim ncnn/tools/CMakeLists.txt , 将出错的add_subdirectory部分注释，然后重新编译：

#add_subdirectory(caffe)
#add_subdirectory(mxnet)
#add_subdirectory(onnx)
#add_subdirectory(darknet) 

# 再次编译，大功告成！
...
Scanning dependencies of target ncnn2int8
[100%] Building CXX object tools/quantize/CMakeFiles/ncnn2int8.dir/ncnn2int8.cpp.o
[100%] Linking CXX executable ncnn2mem
[100%] Built target ncnn2mem
[100%] Linking CXX executable ncnn2int8
[100%] Built target ncnn2int8
[100%] Linking CXX executable ncnnoptimize
[100%] Built target ncnnoptimize
[100%] Linking CXX executable ncnn2table
[100%] Built target ncnn2table 
```
  
* 让我们来看看benchmark表现如何：
```ini
$ cd ncnn/benchmark
$ ../build/benchmark/benchncnn 10 $(nproc) 0 -1
loop_count = 10
num_threads = 4
powersave = 0
gpu_device = -1
cooling_down = 1
          squeezenet  min =  147.96  max =  154.05  avg =  150.12
     squeezenet_int8  min =  133.04  max =  137.67  avg =  134.20
           mobilenet  min =  191.92  max =  198.90  avg =  193.91
      mobilenet_int8  min =  248.32  max =  253.38  avg =  249.93
        mobilenet_v2  min =  114.60  max =  125.16  avg =  116.96
        mobilenet_v3  min =  102.71  max =  107.60  avg =  103.56
          shufflenet  min =   89.58  max =   96.92  avg =   91.51
       shufflenet_v2  min =   99.89  max =  105.60  avg =  101.27
             mnasnet  min =  110.91  max =  116.19  avg =  112.30
     proxylessnasnet  min =  116.37  max =  124.02  avg =  117.75
     efficientnet_b0  min =  198.96  max =  208.59  avg =  201.68
        regnety_400m  min =  150.93  max =  158.69  avg =  152.69
           blazeface  min =   19.67  max =   20.73  avg =   19.92
           googlenet  min =  443.67  max =  456.80  avg =  448.72
      googlenet_int8  min =  399.17  max =  408.48  avg =  403.07
            resnet18  min =  345.82  max =  356.87  avg =  349.39
       resnet18_int8  min =  241.14  max =  251.85  avg =  243.71
             alexnet  min =  179.40  max =  186.67  avg =  181.49
               vgg16  min = 3015.13  max = 3039.28  avg = 3023.86
          vgg16_int8  min = 1418.76  max = 1449.23  avg = 1430.56
            resnet50  min = 1100.30  max = 1113.95  avg = 1105.38
       resnet50_int8  min =  908.36  max = 1020.39  avg =  925.88
      squeezenet_ssd  min =  431.79  max =  445.35  avg =  437.66
 squeezenet_ssd_int8  min =  257.21  max =  268.71  avg =  260.49
       mobilenet_ssd  min =  428.50  max =  445.39  avg =  434.72
  mobilenet_ssd_int8  min =  463.80  max =  474.99  avg =  469.25
      mobilenet_yolo  min = 1167.64  max = 1183.10  avg = 1172.64
  mobilenetv2_yolov3  min =  513.37  max =  528.51  avg =  518.40
         yolov4-tiny  min =  811.46  max =  825.47  avg =  819.41
```
需要注意的是，各个模型的运行时间并不能直接比较，因为模型输入图片大小不一样。具体可参见 'ncnn/benchmark/benchmark.cpp' 文件中的设置：
```ini
// run
benchmark("squeezenet", ncnn::Mat(227, 227, 3), opt);

benchmark("squeezenet_int8", ncnn::Mat(227, 227, 3), opt);

benchmark("mobilenet", ncnn::Mat(224, 224, 3), opt);

benchmark("mobilenet_int8", ncnn::Mat(224, 224, 3), opt);

benchmark("mobilenet_v2", ncnn::Mat(224, 224, 3), opt);

// benchmark("mobilenet_v2_int8", ncnn::Mat(224, 224, 3), opt);

benchmark("mobilenet_v3", ncnn::Mat(224, 224, 3), opt);

benchmark("shufflenet", ncnn::Mat(224, 224, 3), opt);

benchmark("shufflenet_v2", ncnn::Mat(224, 224, 3), opt);

```

* 由于在上述编译时将'add_subdirectory(darknet)'注释了，因此想要使用darknet2ncnn需要重新编译：
```ini
$ cd /ncnn/build/tools/darknet
$ g++ darknet2ncnn.cpp -o darknet2ncnn

# 此时也可能会遇到错误：
In file included from /usr/include/c++/5/unordered_map:35:0,
                 from darknet2ncnn.cpp:26:
/usr/include/c++/5/bits/c++0x_warning.h:32:2: error: #error This file requires compiler and library support for the ISO C++ 2011 standard. This support must be enabled with the -std=c++11 or -std=gnu++11 compiler options.

# 这是由于编译的时候未开启 ISO C++ 2011 的支持选项，无法支持 ISO C++ 11 的有关语法，需要加上参数 -std=c++11：

$ g++ -std=c++11 darknet2ncnn.cpp -o darknet2ncnn
```
路径下生成了darknet2ncnn/文件夹即可。

## 1.模型转换
* 利用darknet2ncnn即可生成 [yolov4-tiny-reflective.bin](https://github.com/ruyueshuo/YOLOv4_Deployment/blob/main/ncnn/yolov4-tiny-opt.bin) 和 [yolov4-tiny-reflective.param](https://github.com/ruyueshuo/YOLOv4_Deployment/blob/main/ncnn/yolov4-tiny-opt.param) 两个文件：
```ini
$ cd /ncnn/tools/darknet
$ ./darknet2ncnn yolov4-tiny-reflective.cfg yolov4-tiny-reflective_best.weights yolov4-tiny-reflective.param yolov4-tiny-reflective.bin 0
Loading cfg...
WARNING: The ignore_thresh=0.700000 of yolo0 is too high. An alternative value 0.25 is written instead.
WARNING: The ignore_thresh=0.700000 of yolo1 is too high. An alternative value 0.25 is written instead.
Loading weights...
Converting model...
83 layers, 91 blobs generated.
NOTE: The input of darknet uses: mean_vals=0 and norm_vals=1/255.f.
NOTE: Remeber to use ncnnoptimize for better performance.
```
* 把新生成的 .param .bin 文件移动到上一层目录，利用ncnnoptimize生成优化后的'yolov4-tiny-opt.param' 和 'yolov4-tiny-opt.bin':
```shell script
cp yolov4-tiny-reflective.param ..
cp yolov4-tiny-reflective.bin ..
cd ..
/ncnnoptimize yolov4-tiny.param yolov4-tiny.bin yolov4-tiny-opt.param yolov4-tiny-opt.bin 0
``` 

## 2.测试
* 把'yolov4-tiny-opt.param' 和 'yolov4-tiny-opt.bin'移动到（ncnn->build->examples）下，运行./yolov4 test.jpg就实现用自己的模型检测目标了.
```ini
$ cd examples
$ ./yolov4 test.jp
NCNN Init time 148.88ms
NCNN detection time 26.31ms
2 = 0.99598 at 213.08 219.12 38.18 x 52.02
2 = 0.96808 at 150.23 213.58 30.01 x 41.93
1 = 0.79230 at 243.54 165.93 27.83 x 25.37
```
可以看到，推理时间仅为26.31ms
* 如果想要修改显示的label，或者保存推理结果等，可以修改'../ncnn/examples/yolov4.cpp'中的相关设置。

## 3.结果
[视频链接](https://www.bilibili.com/video/BV1xZ4y1G7MF/)

