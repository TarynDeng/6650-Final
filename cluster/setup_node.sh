#!/usr/bin/env bash
# Install what one cluster node needs: Java 17, Python 3.12, PySpark, PyTorch (CPU build)
# and the project code. Run on EVERY node (master and workers) as the login user
# (ubuntu on Ubuntu, ec2-user on Amazon Linux 2023). Safe to run again.
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/TarynDeng/6650-Final.git}"
BRANCH="${BRANCH:-main}"
PYSPARK_VERSION="4.3.0"
TORCH_VERSION="2.15.0"
PROJECT="$HOME/6650-Final"
VENV="$HOME/venv"

echo "== system packages"
if command -v apt-get >/dev/null; then
  APT="sudo env DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a apt-get -qq"
  $APT update
  $APT install -y openjdk-17-jre-headless git curl rsync python3-pip
else
  sudo dnf install -y -q java-17-amazon-corretto-headless git rsync python3-pip
fi

echo "== Python 3.12"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh ||
    python3 -m pip install --user -q uv ||
    python3 -m pip install --user -q --break-system-packages uv
fi
uv python install 3.12
[ -x "$VENV/bin/python" ] || uv venv -q --python 3.12 "$VENV"

echo "== project code ($BRANCH)"
if [ ! -d "$PROJECT/.git" ]; then
  git clone -q --branch "$BRANCH" "$REPO_URL" "$PROJECT"
else
  git -C "$PROJECT" fetch -q origin "$BRANCH"
  git -C "$PROJECT" checkout -q "$BRANCH"
  git -C "$PROJECT" pull -q --ff-only origin "$BRANCH"
fi

echo "== Python packages (a few minutes)"
uv pip install -q --python "$VENV/bin/python" "torch==$TORCH_VERSION" \
  --index-url https://download.pytorch.org/whl/cpu
grep -v '^torch' "$PROJECT/requirements.txt" > /tmp/requirements-no-torch.txt
uv pip install -q --python "$VENV/bin/python" -r /tmp/requirements-no-torch.txt \
  "pyspark==$PYSPARK_VERSION"

echo "== environment file ~/spark-env.sh"
SPARK_HOME_DIR="$("$VENV/bin/python" -c 'import os, pyspark; print(os.path.dirname(pyspark.__file__))')"
cat > "$HOME/spark-env.sh" <<EOF
source "$VENV/bin/activate"
export SPARK_HOME="$SPARK_HOME_DIR"
export PYSPARK_PYTHON="$VENV/bin/python"
export SPARK_LOG_DIR="$HOME/spark-logs"
export OMP_NUM_THREADS=1
EOF
grep -q 'spark-env.sh' "$HOME/.bashrc" || echo 'source ~/spark-env.sh' >> "$HOME/.bashrc"

echo "== done on $(hostname)"
java -version 2>&1 | head -1
"$VENV/bin/python" -c 'import sys, torch, pyspark; print("python", sys.version.split()[0], "| torch", torch.__version__, "| pyspark", pyspark.__version__)'
