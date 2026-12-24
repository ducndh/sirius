/*
 * Copyright 2026, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

namespace sirius::vss {

/// A switch's value, or nullptr when it is unset or set to the empty string.
char const* switch_value(char const* name);

/// How a scanned corpus goes to the tiers (SIRIUS_VSS_TIER_HALF).
enum class tier_half_setting {
  automatic,  ///< unset: the general mode wherever it keeps the FP32 rows beside the corpus, else
              ///< FP32
  fp32,       ///< 0, or any value but 2
  general,    ///< 2: the general mode, its FP32 rows inside the corpus batches where not beside
};
tier_half_setting tier_half();

/// SIRIUS_VSS_HALF_FROM_TABLE: on unless set to 0.
bool half_from_table();

}  // namespace sirius::vss
