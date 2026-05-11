/* Any copyright is dedicated to the Public Domain.
   http://creativecommons.org/publicdomain/zero/1.0/ */

"use strict";

/// <reference path="head.js" />

const { BACKENDS } = ChromeUtils.importESModule(
  "chrome://global/content/ml/EngineProcess.sys.mjs"
);

function getMLUtils() {
  return Cc["@mozilla.org/ml-utils;1"].getService(Ci.nsIMLUtils);
}

/**
 * On platforms where this test runs (see skip-if in browser.toml), a prebuilt
 * libonnxruntime is shipped and should be loadable. canUseOnnxNative() probes
 * for it; we expect a true result.
 */
add_task(async function test_can_use_onnx_native_returns_true() {
  const mlUtils = getMLUtils();
  Assert.equal(
    mlUtils.canUseOnnxNative(),
    true,
    "Probe should detect libonnxruntime on platforms where it ships."
  );
});

/**
 * The probe caches its result in a process-wide Atomic. Calling it twice
 * must return the same value, regardless of which call paid the load cost.
 */
add_task(async function test_can_use_onnx_native_is_stable() {
  const mlUtils = getMLUtils();
  const first = mlUtils.canUseOnnxNative();
  const second = mlUtils.canUseOnnxNative();
  Assert.equal(first, second, "Probe result must be stable across calls.");
});

/**
 * When the probe succeeds, chooseBestBackend("best-onnx") should resolve to
 * the native backend rather than the WASM fallback.
 */
add_task(async function test_choose_best_onnx_picks_native() {
  Assert.equal(
    MLEngineParent.chooseBestBackend(BACKENDS.bestOnnx),
    BACKENDS.onnxNative,
    "best-onnx should resolve to onnx-native when libonnxruntime is loadable."
  );
});
