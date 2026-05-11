/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#include "MLUtils.h"

#include <prlink.h>

#include "mozilla/Atomics.h"
#include "mozilla/FileUtils.h"
#include "nsIFile.h"
#include "nsXPCOMPrivate.h"
#include "prsystem.h"
#include <sys/types.h>
#include "nsSystemInfo.h"

#if defined(XP_WIN)
#  include <sysinfoapi.h>
#endif
#if defined(XP_MACOSX)
#  include <sys/sysctl.h>
#  include <mach/mach.h>
#endif
#if defined(XP_LINUX)
#  include <sys/sysinfo.h>
#endif
#include "mozilla/SSE.h"

namespace mozilla::ml {

#if defined(ONNX_RUNTIME) && !defined(MOZ_WIDGET_ANDROID)
namespace {

// Free function so its address can be cast to PRFuncPtr (member function
// pointers can't be). Used to identify the library this code is compiled
// into (libxul) when calling GetLibraryFilePathname. Also performs the
// probe itself.
bool ProbeLibOnnxRuntime() {
#  ifdef XP_WIN
  mozilla::PathString path = mozilla::GetLibraryFilePathname(
      LXUL_DLL, (PRFuncPtr)&ProbeLibOnnxRuntime);
#  else
  mozilla::PathString path = mozilla::GetLibraryFilePathname(
      XUL_DLL, (PRFuncPtr)&ProbeLibOnnxRuntime);
#  endif

  if (path.IsEmpty()) {
    return false;
  }

  nsCOMPtr<nsIFile> libFile;
  if (NS_FAILED(NS_NewPathStringLocalFile(path, getter_AddRefs(libFile))) ||
      NS_FAILED(libFile->SetNativeLeafName(
          MOZ_DLL_PREFIX "onnxruntime" MOZ_DLL_SUFFIX ""_ns))) {
    return false;
  }

  PRLibSpec lspec;
  mozilla::PathString nativePath = libFile->NativePath();
#  ifdef XP_WIN
  lspec.type = PR_LibSpec_PathnameU;
  lspec.value.pathname_u = nativePath.get();
#  else
  lspec.type = PR_LibSpec_Pathname;
  lspec.value.pathname = nativePath.get();
#  endif

  PRLibrary* handle = PR_LoadLibraryWithFlags(lspec, PR_LD_NOW | PR_LD_LOCAL);
  if (!handle) {
    return false;
  }

  PR_UnloadLibrary(handle);
  return true;
}

}  // namespace
#endif

NS_IMPL_ISUPPORTS(MLUtils, nsIMLUtils)

NS_IMETHODIMP MLUtils::GetTotalPhysicalMemory(uint64_t* _retval) {
  *_retval = PR_GetPhysicalMemorySize();
  return NS_OK;
}

NS_IMETHODIMP MLUtils::GetAvailablePhysicalMemory(uint64_t* _retval) {
#if defined(XP_WIN)
  MEMORYSTATUSEX memStatus = {sizeof(memStatus)};

  if (GlobalMemoryStatusEx(&memStatus)) {
    *_retval = memStatus.ullAvailPhys;
  } else {
    return NS_ERROR_FAILURE;
  }
#endif

#if defined(XP_MACOSX)
  mach_port_t host_port = mach_host_self();
  vm_size_t page_size;
  vm_statistics64_data_t vm_stats;
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;

  if (host_page_size(host_port, &page_size) != KERN_SUCCESS ||
      host_statistics64(host_port, HOST_VM_INFO64,
                        reinterpret_cast<host_info64_t>(&vm_stats),
                        &count) != KERN_SUCCESS) {
    return NS_ERROR_FAILURE;
  }

  *_retval =
      static_cast<uint64_t>(vm_stats.free_count + vm_stats.inactive_count) *
      page_size;
#endif

#if defined(XP_LINUX)
  struct sysinfo memInfo{0};
  if (sysinfo(&memInfo) != 0) {
    return NS_ERROR_FAILURE;
  }
  *_retval = memInfo.freeram * memInfo.mem_unit;
#endif

  return NS_OK;
}

NS_IMETHODIMP MLUtils::GetOptimalCPUConcurrency(uint8_t* _retval) {
  ProcessInfo processInfo = {};
  if (!NS_SUCCEEDED(CollectProcessInfo(processInfo))) {
    return NS_ERROR_FAILURE;
  }

#if defined(ANDROID)
  // On android, "big" and "medium" cpus can be used.
  uint8_t cpuCount = processInfo.cpuPCount + processInfo.cpuMCount;
#else
#  ifdef __aarch64__
  // On aarch64 (like macBooks) we want to avoid efficient cores and stick with
  // "big" cpus.
  uint8_t cpuCount = processInfo.cpuPCount;
#  else
  // on x86_64 we're always using the number of physical cores.
  uint8_t cpuCount = processInfo.cpuCores;
#  endif
#endif

  *_retval = cpuCount;

  return NS_OK;
}

NS_IMETHODIMP MLUtils::CanUseLlamaCpp(bool* _retval) {
#ifdef __x86_64__
  *_retval = mozilla::supports_avx2();
#elif defined(__aarch64__)
  *_retval = true;
#else
  *_retval = false;
#endif

  return NS_OK;
}

NS_IMETHODIMP MLUtils::CanUseOnnxNative(bool* _retval) {
  // ONNX_RUNTIME is defined at build time when a prebuilt onnxruntime is
  // bootstrapped for this target (see toolkit/moz.configure). The artifact-
  // build path defines it whenever a toolchain task exists in
  // taskcluster/kinds/toolchain/onnx.yml; Android tasks are declared there
  // but no Android build kind currently fetches them, so the .so doesn't
  // actually ship on Android. Exclude Android explicitly until that's
  // untangled.
  //
  // The compile-time define says we should have shipped libonnxruntime, but
  // it may be missing or unloadable (broken install, removed by an admin,
  // arch mismatch). Probe by actually attempting to load it once per
  // process and cache the result. This matches what GetOrtAPI does at first
  // inference time, so if the load fails here it would have failed there
  // too.
#if !defined(ONNX_RUNTIME) || defined(MOZ_WIDGET_ANDROID)
  *_retval = false;
  return NS_OK;
#else
  static mozilla::Atomic<int> sCached(-1);
  int cached = sCached;
  if (cached != -1) {
    *_retval = cached == 1;
    return NS_OK;
  }

  bool loadable = ProbeLibOnnxRuntime();
  sCached = loadable ? 1 : 0;
  *_retval = loadable;
  return NS_OK;
#endif
}

}  // namespace mozilla::ml
