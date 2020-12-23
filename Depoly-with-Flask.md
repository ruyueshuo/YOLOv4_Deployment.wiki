# 利用Flask部署模型
首先在`app.py`中设置模型的相关参数，如`--weights`,`--config_file`,`--data_file`,然后启动服务：
```sh
python3 app.py
```
然后启动客户端，检测相应的图片或者视频。
```sh
python3 client.py
```