// Copyright (c) 2026 Cloudflare, Inc.
// Licensed under the Apache 2.0 license found in the LICENSE file or at:
//     https://opensource.org/licenses/Apache-2.0

#![no_main]
libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    wasm_minify_fuzz::eh::check(data);
});
