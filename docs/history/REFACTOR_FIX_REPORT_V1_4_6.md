# NILO Workspace v1.4.6 Refactor Fix Report

## انجام شد
- `apps/nilo-server` به launcher واقعی کاهش داده شد و dependencyهای اضافی آن حذف شد.
- `nilo-runtime` به crateهای مستقل وصل شد: `nilo-dashboard`, `nilo-ollama`, `nilo-models`, `nilo-learning`, `nilo-reasoning`, `nilo-memory`.
- خطای قطعی در `nilo-reasoning` اصلاح شد: ترتیب آرگومان `query_text` درست شد.
- `nilo-ollama` از اسکلت خارج شد و قابلیت‌های `list_models`, `preload_all_keepalive`, `prompt_model`, `prompt_all_models` دارد.
- `nilo-models` قابلیت نوشتن manifest مستقل گرفت.
- `nilo-learning` قابلیت replay/compact/prune مستقل گرفت.
- `nilo-dashboard` قابلیت ساخت snapshot runtime boundary گرفت.
- `nilo-runtime` در startup وضعیت crateهای مستقل را bootstrap می‌کند و فایل `nilo_workspace_boundary_status.json` می‌نویسد.
- شرط‌های تکراری `NILO_V1_FULL_TENSOR_WAVE` و تکرارهای LoRA در runtime پاک‌سازی شدند.

## هنوز باقی‌مانده
- بسیاری از منطق legacy هنوز در `crates/nilo-runtime/src/modules` است، چون انتقال کامل به crateهای مستقل بدون اجرای `cargo check` مرحله‌ای ریسک زیادی دارد.
- نام‌های `moduleXX` هنوز در ماژول‌های legacy وجود دارند؛ این نسخه آن‌ها را حذف نکرده تا منطق قبلی نشکند.
- در این محیط `cargo` نصب نیست، بنابراین تست نهایی باید روی سرور انجام شود.

## تست پیشنهادی
```bash
cargo check
NILO_NO_CHAT=1 cargo run --release
NILO_V1_TEST_QUESTION="test" cargo run --release
NILO_OLLAMA_PRELOAD_ALL=1 cargo run --release
```
