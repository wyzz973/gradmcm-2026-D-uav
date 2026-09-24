# 一键命令（在 uav_rescue/ 目录下执行 make <目标>）
PY := uv run python

.PHONY: help setup data q1 q2 q3-comm q3 q4 figures-q1 test lint all clean-interim

help:
	@echo "make setup       创建/同步 Python 环境（uv）"
	@echo "make data        数据预处理与清洗 → data/processed/（含数据质量报告）"
	@echo "make q1          问题一：求解 + 交叉验证 + 参数分析 + 校验 + 导出"
	@echo "make q2          问题二：下界与价格与分支 + ALNS↔CP-SAT 迭代 + 权衡分析 + 资源弹性 + 校验 + 导出（约 95 min）"
	@echo "make q3-comm     问题三通信预处理：链路、盲区库、选站、中继参数（约 3 min）"
	@echo "make q3          问题三：序贯 / 一体化 / 交替三种方法 + 权衡分析 + 校验 + 导出（约 45 min）"
	@echo "make q4          问题四：分区枚举 + MILP 交叉验证 + 缺口归因 + 校验 + 导出（约 1 min）"
	@echo "make figures-q1  问题一图表（待讨论后启用）"
	@echo "make test        运行全部测试"
	@echo "make lint        代码检查（ruff）"
	@echo "make all         data → q1 → figures-q1 → test"

setup:
	uv sync --extra dev
	git config core.hooksPath .githooks

data:
	$(PY) scripts/prepare_data.py

q1:
	$(PY) scripts/run_q1.py

q2:
	$(PY) scripts/run_q2.py

q3-comm:
	$(PY) scripts/q3_comm_prepare.py

q3:
	$(PY) scripts/run_q3.py

q4:
	$(PY) scripts/run_q4.py

figures-q1:
	@echo "图表待讨论后制作（草稿见 notebooks/viz_draft/）"

test:
	uv run pytest

lint:
	uv run ruff check src tests scripts

all: data q1 q2 q3-comm q3 q4 test

clean-interim:
	rm -rf data/interim/* experiments/*
