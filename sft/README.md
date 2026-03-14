# 配置教程
+ 安装MiniConda：
```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
```

# 安装依赖

```bash
pip install -r requirement.txt
```

# 运行代码
```bash
# 数据处理
python -u prepare_data.py

# 执行lora微调
python -u train_lora.py

# 等待模型训练完成之后，执行合并lora
python -u merge.py

# 合并完成之后，就可以执行test_lora.py测试运行结果
python -u test_lora.py
```

# 微调效果
可以看到，模型的思考已经有了think模型了
![screen.png](screen.png)


# 参考文档
https://zhuanlan.zhihu.com/p/1903848838214705484
