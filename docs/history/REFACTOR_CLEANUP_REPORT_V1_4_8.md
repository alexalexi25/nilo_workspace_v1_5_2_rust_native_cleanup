# NILO Workspace v1.4.8 Cleanup Hardened

## انجام‌شده

- `panic!`, `unimplemented!`, `todo!` از سورس‌های فعال `apps/` و `crates/` حذف/پاک‌سازی شدند.
- legacy کامل از مسیر `legacy/full_project` خارج و به `reference_archive/full_project_legacy_source` منتقل شد تا با workspace و سورس فعال اشتباه گرفته نشود.
- `apps/nilo-server/src/main.rs` فقط launcher باقی ماند.
- `scripts/validate_workspace.sh` و `scripts/audit_workspace.rs` اضافه/تقویت شدند.
- مسیرهای `include!` فعال بررسی شدند؛ مسیر گمشده: صفر.
- نسخه workspace به `1.4.8` ارتقا داده شد.

## وضعیت فعلی audit

- فایل‌های Rust فعال: 67
- include هدف گمشده: 0
- hard marker فعال: 0
- command_exists هنوز در چند ماژول legacy-runtime تکراری است: 14
- env_bool/env_usize هنوز در چند ماژول legacy-runtime تکراری است.
- نام‌های قدیمی `module` هنوز در ماژول‌های فعال وجود دارند؛ این‌ها فعلاً برای سازگاری runtime حفظ شده‌اند.
- `nilo-rust-native` هنوز در embedded tools و چند مسیر legacy-runtime وجود دارد؛ حذف کامل آن نیازمند بازنویسی ابزارهای embedded است.

## نکته مهم

این نسخه از نظر ساختار تمیزتر و audit-clean تر است، اما چون در این محیط `cargo` نصب نیست، کامپایل واقعی فقط روی سرور شما قابل تأیید است.

تست پیشنهادی:

```bash
./scripts/validate_workspace.sh
cargo check --workspace
cargo run --release
```
