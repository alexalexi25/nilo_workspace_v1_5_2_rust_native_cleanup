# NILO workspace rebuild v1.4.0

این نسخه کد تک‌فایلی NILO را به ساختار workspace چندبخشی شبیه ResonanceDB بازسازی می‌کند.

## ساختار جدید

```text
nilo_workspace/
├─ Cargo.toml
├─ apps/
│  └─ nilo-server/              # باینری اصلی؛ cargo run از ریشه همین را اجرا می‌کند
├─ crates/
│  ├─ nilo-core/                # helperها، env، command_exists، safe_name
│  ├─ nilo-memory/              # حافظه موجی Rust-native شبیه ResonanceDB
│  ├─ nilo-runtime/             # runtime اصلی NILO؛ legacy code به ماژول‌های جدا شکسته شده
│  ├─ nilo-dashboard/           # مرز جدا برای داشبورد
│  ├─ nilo-ollama/              # مرز جدا برای Ollama/consensus
│  ├─ nilo-models/              # مرز جدا برای model discovery/tensors
│  ├─ nilo-learning/            # مرز جدا برای self-learning
│  └─ nilo-reasoning/           # مرز جدا برای self-reasoning
└─ external/
   └─ ResonanceDB-main/         # پروژه اصلی ResonanceDB به‌عنوان reference/vendor
```

## حافظه ResonanceDB

کل پروژه Java/C ResonanceDB مستقیماً داخل Rust کامپایل نشده؛ چون build system و runtime جدا دارد.
اما:
- سورس اصلی آن در `external/ResonanceDB-main` قرار گرفت.
- یک پیاده‌سازی Rust-native در `crates/nilo-memory` اضافه شد.
- runtime اصلی هنگام startup آن را bootstrap می‌کند.
- مسیر ذخیره حافظه:

```text
./model_dir/nilo_wave_brain/resonance_memory_db/
```

## قابلیت‌های `nilo-memory`

- `WavePattern`
- `amplitude[]`
- `phase[]`
- `frequency`
- `energy`
- `quality`
- `dedupe`
- `compact`
- `resonance query`
- ذخیره JSONL segment-style
- manifest مستقل

## تغییر معماری

قبل:

```text
src/main.rs  # حدود ۲۶ هزار خط
```

بعد:

```text
crates/nilo-runtime/src/lib.rs
crates/nilo-runtime/src/modules/*.rs
apps/nilo-server/src/main.rs
```

باینری اصلی فقط این را اجرا می‌کند:

```rust
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    nilo_runtime::run().await
}
```

## اجرای پروژه

از ریشه پروژه:

```bash
cargo check
cargo run --release
```

با CUDA:

```bash
cargo run --release --features cuda
```

با Metal:

```bash
cargo run --release --features metal
```

## نکته مهم

این بازسازی، پروژه را از حالت single-file monolith خارج می‌کند اما برای مهاجرت کامل production هنوز بهتر است در مراحل بعدی منطق واقعی هر حوزه از `nilo-runtime` به crate خودش منتقل شود. الان مرز crateها ساخته شده و ماژول‌های legacy از main جدا شده‌اند.
