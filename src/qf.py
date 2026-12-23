"""Quafu 平台接口封装：Token 读取、芯片校准信息、QASM 生成与任务提交。
Token 只从环境变量 QUAFU_TOKEN 或仓库根目录 private/quafu.json 读取，请勿把凭据写入代码或提交入库。
如需代理访问，请自行设置 HTTPS_PROXY / HTTP_PROXY 环境变量（requests 自动识别）。
"""
import json, os, time
import requests

def get_token():
    tok = os.environ.get("QUAFU_TOKEN")
    if tok:
        return tok
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "private", "quafu.json")
    if os.path.exists(p):
        return json.load(open(p))["api_token"]
    raise RuntimeError("未找到 Quafu Token：请设置 QUAFU_TOKEN，或创建 private/quafu.json（含 api_token 字段）")

def task():
    """quafusqc 默认 requests 无超时；替换为带超时与重试的实现，避免网络波动时挂起。"""
    from quafu import Task
    def request(self, url, data={}, method="get"):
        for att in range(8):
            try:
                if method == "get":
                    res = self.session.get(url, headers={"token": self.token}, timeout=30)
                else:
                    res = self.session.post(url, data=json.dumps(data), headers={"token": self.token}, timeout=60)
                return json.loads(res.content.decode())
            except (requests.RequestException, ValueError):
                time.sleep(3 + 3 * att)
                self.session = requests.Session()
        raise RuntimeError("quafu request failed: " + url.split("?")[0])
    Task.request = request
    return Task(get_token())

def chip(name="Baihua"):
    from quark.circuit import Backend
    return Backend(name).chip_info

def qasm(thetas):
    """每个逻辑比特 i：ry(theta_i) 后测量到 c[i]。theta=0 不加门（等价于恒等）。"""
    n = len(thetas)
    L = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];", f"creg c[{n}];"]
    for i, th in enumerate(thetas):
        if th > 1e-9:
            L.append(f"ry({th:.6f}) q[{i}];")
    for i in range(n):
        L.append(f"measure q[{i}] -> c[{i}];")
    return "\n".join(L) + "\n"

def submit(t, name, thetas, qubits, chipname="Baihua", shots=1024):
    return t.run({"chip": chipname, "name": name, "circuit": qasm(thetas), "shots": shots,
                  "options": {"compiler": "quarkcircuit", "correct": False, "open_dd": None, "target_qubits": qubits}})
