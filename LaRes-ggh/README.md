## 环境配置

1. 首先安装了 python3.8，并创建激活了虚拟环境
2. 安装了 PyTorch（torch=1.13.1，torchvision==0.14.1）
> pip install torch==1.13.1 torchvision==0.14.1 --index-url https://download.pytorch.org/whl/cpu
> 
> 中间出了各种问题，好在最终成功安装
3. 安装 gym/mujoco 栈
> pip install gym==0.23.1 gym-notices==0.0.8 gymnasium==0.29.1
> pip install mujoco==2.3.7
> pip install numpy==1.23.0
> pip install scipy==1.10.1
> pip install opencv-python==4.10.0.84
4. 安装业务依赖
> pip install openai==1.97.1 wandb==0.22.3
5. 装 metaworld
> 由于 LaRes 所用的 metaworld 是其调整过的，所以直接复制粘贴就好了
> 
> 遇到了点问题，无人类奖励初始化的版本所用到的五个任务中没有 get_dict() 方法，所以让 AI 加了

## 修复日志

1. 12.1 尝试跑冒烟测试时，出现 `KeyError: 2` 错误，以及 LaRes 的 SAC 顺序似乎并不对
- 尝试解决 1：先修复 `KeyError: 2` 错误：LaRes_from_scratch.py 864
- 出现新问题：`KeyError: 3` 错误，原因是 reward_list 长度的不合适
- 尝试解决 2：LaRes_from_scratch.py 873
- 出现新问题：重标注出现错误，推测可能要先去修复 SAC 的问题
- 尝试解决 3：
    - sac.py 563
    - LaRes_from_scratch.py 892
- 依旧没有解决
- 尝试解决 4：utils.py 213
- 出现新问题：忙等、卡死
- 尝试解决 5：
    - utils.py 134
    - utils.py 141 在 134 的基础上又改
此时已经可以顺利训练！作备份

- 出现新隐患：
    - 训练了不到 25000 步，中转站的模型就突然不可用，虽然现在又可用了
- 尝试解决 6：为了防止训练过程因此等情况而崩溃，需要修复 exit() 隐患
    - LaRes_from_scratch.py 253 343 358
此时已经可以完整训练！但是突然发现用的是 gpt-4.1-mini
> 先记录下此时用的是什么指令
```
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
```

``` 
export WANDB_MODE=offline
export WANDB_API_KEY=offline

# 任务 1
nohup python LaRes_from_scratch.py \
  --env-name='window-close-v2' --model='gpt-4.1-mini' \
  --windows-length=500 --total-timesteps=100000 --LLM_freq=25000 \
  --eval-episodes=10 --seed=1 > logs/close_base.log 2>&1 &
echo "close PID: $!"

sleep 5

# 任务 2
nohup python LaRes_from_scratch.py \
  --env-name='window-open-v2' --model='gpt-4.1-mini' \
  --windows-length=200 --total-timesteps=100000 --LLM_freq=25000 \
pgrep -cf "LaRes_from_scratch.py"ogs/open_base.log 2>&1 & 
```

```
echo "=== 进程数 ==="
echo "主进程: $(pgrep -cf 'LaRes_from_scratch.py')"
echo "Worker: $(pgrep -cf 'spawn_main')"

echo ""
echo "=== 日志大小 ==="
ls -lh logs/close_base.log logs/open_base.log

echo ""
echo "=== close 进度 ==="
grep -E "Success!|Avg train time|EA best" logs/close_base.log | tail -3

echo ""
echo "=== open 进度 ==="
grep -E "Success!|Avg train time|EA best" logs/open_base.log | tail -3
```

```
# 1. 进程还在吗
pgrep -af "LaRes_from_scratch|spawn_main" || echo "无进程"

# 2. 日志最后 40 行（关键！）
tail -40 logs/close_base.log

# 3. 日志最后 40 行
tail -40 logs/open_base.log

# 4. 文件修改时间
ls -l --time-style=+%H:%M:%S logs/close_base.log logs/open_base.log
date +%H:%M:%S
```

```
echo "===== window-close-v2 曲线 ====="
grep -oE "^[0-9]+ +EA best +[0-9.]+" logs/close_base.log

echo ""
echo "===== window-open-v2 曲线 ====="
grep -oE "^[0-9]+ +EA best +[0-9.]+" logs/open_base.log

echo ""
echo "===== 成功率（如果有）====="
grep -oE "all_individual_success_rates \[.*\]" logs/close_base.log | tail -3
grep -oE "all_individual_success_rates \[.*\]" logs/open_base.log | tail -3

echo ""
echo "===== 进化次数 ====="
echo "close: $(grep -c 'Refresh all data' logs/close_base.log) 次"
echo "open:  $(grep -c 'Refresh all data' logs/open_base.log) 次"
```



- 由于只设置了两个任务所以觉得太少，但是尝试三个任务并行又会思索，所以最终决定三个任务串行，虽然耗时，但是不会死锁而且可以用 4o-mini 对齐原文

- 出现新问题：原文用的是 3 个精英，所以需要对齐
- 尝试解决 7：
- 结果：3 个精英会发生死锁，所以最终不采用 3 个精英
- 怎么一个精英也不行了，刚才还可以的

12.01.21.00 换回了 100000|25000，用的是 gpt-4o-mini，但是这次成功率全是 0
- 记录下训练过程所用的查找的代码

```
echo "训练次数: $(grep -c 'Avg train time' logs/close_ok.log)"
echo "进度: $(grep -oE '^[0-9]+ +EA best' logs/close_ok.log | tail -1)"
date +%H:%M:%S
```

echo "训练次数: $(grep -c 'Avg train time' logs/open_final.log)"
echo "进度: $(grep -oE '^[0-9]+ +EA best' logs/open_final.log | tail -1)"
date +%H:%M:%S

echo "训练次数: $(grep -c 'Avg train time' logs/close_4o_s1.log)"
echo "进度: $(grep -oE '^[0-9]+ +EA best' logs/close_4o_s1.log | tail -1)"
date +%H:%M:%S

cd /root/projects/LaRes-ggh
echo "=== 进程 ==="
pgrep -af "LaRes_from_scratch" || echo "无进程（可能已完成）"
echo ""
echo "=== 进度 ==="
grep -oE "^[0-9]+ +EA best" logs/drawer_fix.log | tail -1
echo ""
echo "=== 最后 3 行 ==="
tail -3 logs/drawer_fix.log

- 在执行最后一个 drawer-open-v2 任务时发现其任务描述中多了 "，导致 JSON 解析失败
- 解决方法：删除多余的 "
- 遇到新问题，似乎 dict() 有问题
- 尝试解决 7：metaworld/envs/mujoco/sawyer_xyz/v2/sawyer_drawer_open_v2.py 131
- 遇到新问题，get_dict() 不够健壮 —— 如果在 reset() 后调用就会崩
- 解决方法：执行以下指令
```
cd /root/projects/LaRes-ggh/metaworld/envs/mujoco/sawyer_xyz/v2

# 备份
for f in sawyer_window_close_v2.py sawyer_window_open_v2.py sawyer_button_press_v2.py sawyer_door_close_v2.py sawyer_drawer_open_v2.py; do
  cp "$f" "$f.bak2"
done

python - <<'PYEOF'
import os, re

files = [
    "sawyer_window_close_v2.py",
    "sawyer_window_open_v2.py",
    "sawyer_button_press_v2.py",
    "sawyer_door_close_v2.py",
    "sawyer_drawer_open_v2.py",
]

for f in files:
    if not os.path.exists(f):
        print(f"  SKIP {f} (不存在)")
        continue
    s = open(f, encoding="utf-8").read()
    orig = s

    # 所有 self.action / self.obs 都加 getattr 兜底
    s = s.replace('"actions": self.action,', '"actions": getattr(self, "action", np.zeros(self.action_space.shape[0])),')
    s = s.replace('"action": self.action,',  '"action": getattr(self, "action", np.zeros(self.action_space.shape[0])),')
    s = s.replace('"obs": self.obs,',       '"obs": getattr(self, "obs", self._get_obs()),')

    if s != orig:
        open(f, "w", encoding="utf-8").write(s)
        print(f"  OK   {f}")
    else:
        print(f"  NOCHG {f}")
PYEOF

# 语法检查
for f in sawyer_window_close_v2.py sawyer_window_open_v2.py sawyer_button_press_v2.py sawyer_door_close_v2.py sawyer_drawer_open_v2.py; do
  python -m py_compile "$f" && echo "COMPILE OK $f"
done
```
- 执行完毕后，经过验证发现 两个目标之外的任务并未完全解决

## 数据记录

- close_base_40mini_see1、open_base_40mini_see1，使用种子 1 的第一次实验
- close_40_s1，使用种子 1 的第二次实验
- close_4o_s2，使用种子 2 的第一次实验，出现 NaN