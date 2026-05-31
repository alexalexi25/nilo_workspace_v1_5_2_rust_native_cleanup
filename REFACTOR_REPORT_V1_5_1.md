# Nilo Workspace v1.5.1 Refactor Cleanup

## انجام‌شده

- `nilo-runtime/src/engine.rs` از فایل بزرگ ۴۸۲۸ خطی به launcher داخلی ۴۰ خطی تبدیل شد.
- بدنه runtime به دو فایل جدا تقسیم شد:
  - `engine_core.rs`
  - `engine_modules.rs`
- helperهای مشترک در `nilo-core` کامل‌تر شدند:
  - `env_bool_default`
  - `env_bool_false_allowed`
  - `env_bool_any`
  - `env_usize_any`
- بخش زیادی از helperهای یک‌خطی تکراری به delegation به `nilo_core` تبدیل شد.
- audit script اصلاح شد تا همه `include!`ها را در کل workspace بررسی کند، نه فقط `lib.rs`.
- مسیرهای `include!` بررسی شدند: missing = 0.
- `panic! / unimplemented! / todo!` در سورس فعال: 0.
- نسخه workspace به `1.5.1` تغییر کرد.

## باقی‌مانده آگاهانه

- نام‌های تاریخی `v1module` هنوز در نام فایل/ماژول‌ها وجود دارد، چون حذف کاملشان بدون شکستن API نیازمند migration مرحله‌ای است.
- `python3` هنوز برای ابزارهای اختیاری LoRA/adapter باقی مانده؛ این بخش‌ها runtime اصلی نیستند و مرز آن در `docs/PYTHON_TOOLING_BOUNDARY.md` مشخص شده است.
- چند فایل بزرگ هنوز نیاز به شکستن semantic دارند، مخصوصاً:
  - `engine_core.rs`
  - `engine_modules.rs`
  - `nilo_app_manager_v1module45_parts/dashboard.rs`
  - `nilo_v1_self_reasoning_learning_core.rs`

## تست پیشنهادی روی سرور

```bash
./scripts/validate_workspace.sh
cargo check --workspace
cargo run --release
```
