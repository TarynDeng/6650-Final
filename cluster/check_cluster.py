"""Check that every Spark worker can run the project's Python code.

Run on the master:  spark-submit --master spark://<MASTER_PRIVATE_IP>:7077 check_cluster.py
One task per worker core; each reports its machine, Python, PyTorch and a short timing.
"""

import socket
import sys
import time

from pyspark.sql import SparkSession


def probe(task_id: int) -> tuple:
    import os

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch

    torch.set_num_threads(1)
    start = time.perf_counter()
    x = torch.randn(256, 256)
    for _ in range(200):
        x = torch.tanh(x @ x / 256)
    return (socket.gethostname(), task_id, sys.version.split()[0], torch.__version__,
            round(time.perf_counter() - start, 2))


def main() -> None:
    spark = SparkSession.builder.appName("check-cluster").getOrCreate()
    sc = spark.sparkContext
    slots, waited = sc.defaultParallelism, 0
    while waited < 30:  # give every worker's executor time to register
        time.sleep(2)
        waited += 2
        if sc.defaultParallelism == slots and waited >= 6:
            break
        slots = sc.defaultParallelism
    rows = sc.parallelize(range(slots), slots).map(probe).collect()
    print(f"\n{slots} task slots")
    print(f"{'host':<28}{'task':>5}  {'python':<9}{'torch':<14}{'seconds':>8}")
    for host, task, py, tv, secs in sorted(rows):
        print(f"{host:<28}{task:>5}  {py:<9}{tv:<14}{secs:>8}")
    machines = len({r[0] for r in rows})
    print(f"\n{machines} machines answered; similar seconds on every row = no slow node.")
    spark.stop()


if __name__ == "__main__":
    main()
