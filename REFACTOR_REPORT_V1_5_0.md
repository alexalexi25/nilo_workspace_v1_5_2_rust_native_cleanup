# NILO Workspace v1.5.0 Production Cleanup

## اصلاحات انجام‌شده

- `apps/nilo-server/src/main.rs` فقط launcher باقی ماند.
- `crates/nilo-runtime/src/lib.rs` از runtime بزرگ جدا شد و فقط boundary/export سبک است.
- بدنه runtime به `crates/nilo-runtime/src/engine.rs` منتقل شد.
- ماژول بزرگ app manager شکسته شد:
  - `nilo_app_manager_v1module45.rs` فقط wrapper است.
  - `nilo_app_manager_v1module45_parts/installer.rs` برای نصب/plan نرم‌افزار.
  - `nilo_app_manager_v1module45_parts/dashboard.rs` برای API و داشبورد.
- گزارش‌های قدیمی از ریشه پروژه به `docs/history/` منتقل شدند.
- `scripts/validate_workspace.sh` سریع‌تر شد و مسیرهای `include!` را دقیق چک می‌کند.
- مسیرهای `include!` گمشده: صفر.
- `panic!`, `unimplemented!`, `todo!` در سورس Rust فعال: صفر.

## مواردی که عمداً حفظ شدند

- نام‌های تاریخی `v1module` برای سازگاری با entry pointهای قدیمی حفظ شدند؛ rename کامل بدون `cargo check` روی سرور ریسک شکستن فراخوانی‌ها دارد.
- ارجاع‌های `python3` برای ابزارهای اختیاری LoRA/adapter/benchmark باقی مانده‌اند و در `docs/PYTHON_TOOLING_BOUNDARY.md` مستند شده‌اند.
- helperهای محلی که رفتار یا signature متفاوت داشتند حذف نشدند؛ `nilo-core` مرجع canonical است، ولی حذف کامل wrapperها باید با تست کامپایل انجام شود.

## تست پیشنهادی روی سرور

```bash
./scripts/validate_workspace.sh
cargo check --workspace
cargo run --release
```
