/*
 * Copyright (c) 2026 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once

// Include this before any ATen, c10 or torch header in a CUDA source.
//
// With NDEBUG defined, PyTorch's Macros.h redeclares _wassert as dllimport under MSVC. nvcc has
// already seen CUDA's own declaration in crt/common_functions.h, which is not dllimport, and stops
// with "redeclaration cannot add dllexport/dllimport to _wassert". Without NDEBUG, Macros.h uses
// the existing declaration. So read that one header (it has an include guard) with NDEBUG off, and
// restore NDEBUG for everything after it.
#if defined(_MSC_VER) && defined(__CUDACC__) && defined(NDEBUG)
#undef NDEBUG
#include <c10/macros/Macros.h>
#define NDEBUG 1
// assert() follows NDEBUG at each inclusion: make it a no-op again.
#include <cassert>
#endif
