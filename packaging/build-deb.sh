#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="${VERSION:-0.1.0}"
ARCH="${DEB_ARCH:-amd64}"
STAGE="$ROOT/dist/pkg"
OUT="$ROOT/dist"
rm -rf "$STAGE"
mkdir -p "$STAGE/usr/bin" "$STAGE/usr/share/doc/coratex" "$STAGE/DEBIAN" "$OUT"
cargo build --release --bins --manifest-path "$ROOT/Cargo.toml"
install -m 0755 "$ROOT/target/release/CoraTexCli" "$STAGE/usr/bin/CoraTexCli"
install -m 0755 "$ROOT/target/release/train" "$STAGE/usr/bin/coratex-train"
install -m 0755 "$ROOT/target/release/chat" "$STAGE/usr/bin/coratex-chat"
cat > "$STAGE/DEBIAN/control" <<CONTROL
Package: coratex-cli
Version: $VERSION
Section: utils
Priority: optional
Architecture: $ARCH
Maintainer: CoraTex Project
Description: CoraTex neural model terminal controller
 Interactive terminal interface for training and controlling CoraTex models.
CONTROL
dpkg-deb --build "$STAGE" "$OUT/coratex-cli_${VERSION}_${ARCH}.deb"
echo "Created $OUT/coratex-cli_${VERSION}_${ARCH}.deb"
