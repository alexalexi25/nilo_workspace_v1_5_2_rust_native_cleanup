# NILO Workspace v1.4.5 Refactor Report

## انجام‌شده

- `apps/nilo-server/src/main.rs` به launcher بسیار کوچک تبدیل شد و فقط `nilo_runtime::run().await` را اجرا می‌کند.
- نسخه کامل قبلی `main.rs` برای اطمینان در `apps/nilo-server/src/legacy/main_pre_v1_4_5.rs` حفظ شد.
- کد اجرایی اصلی در crate واقعی `crates/nilo-runtime` متمرکز شد.
- ماژول‌های runtime از پوشه تخت `modules/` به زیرپوشه‌های موضوعی منتقل شدند:
  - `modules/memory`
  - `modules/ollama`
  - `modules/dashboard`
  - `modules/models`
  - `modules/learning`
  - `modules/runtime`
- مسیرهای `include!` در `nilo-runtime/src/lib.rs` به مسیرهای جدید اصلاح شدند.
- تکرار app-side کدهای ماژولار حذف شد تا فقط یک runtime اصلی فعال بماند.
- crateهای boundary که قبلاً placeholder بودند، API واقعی پایه گرفتند:
  - `nilo-ollama`: کشف مدل‌های Ollama و preload با keep-alive
  - `nilo-models`: کشف دایرکتوری مدل‌ها
  - `nilo-dashboard`: snapshot و CSS responsive
  - `nilo-learning`: quality gate و insert در resonance memory
  - `nilo-reasoning`: reasoning trace مبتنی بر resonance query
- `nilo-memory` و هسته Rust-native ResonanceDB حفظ شدند.

## نکته مهم

در این محیط `cargo` نصب نیست، پس تست نهایی کامپایل انجام نشد. روی سرور اجرا کن:

```bash
cargo check
cargo run --release
```

## وضعیت صداقت فنی

این نسخه دیگر split ظاهری قبلی نیست: باینری اصلی از crate `nilo-runtime` استفاده می‌کند و `main.rs` سنگین app حذف شده است. با این حال، بخشی از منطق legacy هنوز داخل `nilo-runtime` با نام‌های قدیمی وجود دارد تا رفتار پروژه نشکند. پاک‌سازی کامل semantic nameها باید بعد از پاس شدن `cargo check` انجام شود.
