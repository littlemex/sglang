# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""The request-to-token table is charged to the KV budget.

``_build_req_to_token_pool`` allocates the table after the KV pool, out of
whatever ``_profile_available_bytes`` left for activations and graphs, not
out of the KV budget. At a long context this table is several GiB and used
to make a PD decode worker fail to start at the automatic memory fraction
(a 1M-token-context worker resolved 2,048 rows, an 8.00 GiB table, and only
1.9 GiB left for its decode buffers). ``_resolve_memory_pool_config`` now
charges the table's bytes to the KV budget before sizing the pool.

    python -m pytest test/registered/unit/mem_cache/test_kv_cache_configurator_req_to_token_budget.py -v
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.mem_cache import kv_cache_configurator as kcc
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_GIB = 1 << 30


def _configurator(*, context_len, mambaish_config=None):
    configurator = kcc.KVCacheConfigurator.__new__(kcc.KVCacheConfigurator)
    configurator.model_config = SimpleNamespace(
        context_len=context_len, hf_config=None
    )
    configurator.mambaish_config = mambaish_config
    return configurator


class TestReqToTokenPoolBytes(CustomTestCase):
    """``_req_to_token_pool_bytes`` must match what ``_build_req_to_token_pool``
    (via ``DecodeReqToTokenPool.__init__`` / ``ReqToTokenPool.__init__``)
    actually allocates: ``(rows + pre_alloc_size + 1) * row_width * 4`` bytes."""

    def _bytes(self, *, max_running_requests, context_len, disagg, mambaish_config=None):
        configurator = _configurator(
            context_len=context_len, mambaish_config=mambaish_config
        )
        with (
            patch.object(kcc, "get_disagg", return_value=disagg),
            patch.object(
                kcc, "get_mm", return_value=SimpleNamespace(uocr_doc_split=False)
            ),
            patch.object(kcc, "is_unlimited_ocr_v2", return_value=False),
            patch.object(
                kcc, "get_req_to_token_row_width", side_effect=lambda ctx: ctx
            ),
        ):
            return configurator._req_to_token_pool_bytes(max_running_requests)

    def test_matches_the_measured_1m_context_pd_decode_table(self):
        # python3 -m sglang.launch_server ... --disaggregation-mode decode
        # --context-length 1048576: resolved max_running_requests=2048, and
        # the table the issue measured at 8.06 / 8.05 GB (rank 0, both
        # images) came out of the activation reserve instead of the KV
        # budget.
        disagg = SimpleNamespace(
            enable_pd_role_switch=False,
            disaggregation_mode="decode",
            disaggregation_decode_extra_slots=0,
        )
        nbytes = self._bytes(
            max_running_requests=2048, context_len=1_048_576, disagg=disagg
        )
        self.assertAlmostEqual(nbytes / _GIB, 8.00, delta=0.01)

    def test_scales_with_pre_alloc_size(self):
        disagg = SimpleNamespace(
            enable_pd_role_switch=False,
            disaggregation_mode="decode",
            disaggregation_decode_extra_slots=256,
        )
        with_extra = self._bytes(
            max_running_requests=2048, context_len=8192, disagg=disagg
        )
        disagg_without_extra = SimpleNamespace(
            enable_pd_role_switch=False,
            disaggregation_mode="decode",
            disaggregation_decode_extra_slots=0,
        )
        without_extra = self._bytes(
            max_running_requests=2048, context_len=8192, disagg=disagg_without_extra
        )
        self.assertEqual(with_extra - without_extra, 256 * 8192 * 4)

    def test_non_decode_launch_has_no_pre_alloc_rows(self):
        disagg = SimpleNamespace(
            enable_pd_role_switch=False,
            disaggregation_mode="null",
            disaggregation_decode_extra_slots=None,
        )
        nbytes = self._bytes(max_running_requests=4096, context_len=32768, disagg=disagg)
        self.assertEqual(nbytes, (4096 + 1) * 32768 * 4)

    def test_mambaish_config_skips_the_charge(self):
        # HybridReqToTokenPool / HybridMambaDecodeReqToTokenPool carry mamba
        # state buffers this formula does not model; the correction must not
        # run for them, so they keep the table coming out of the post-pool
        # reserve exactly as before this change.
        disagg = SimpleNamespace(
            enable_pd_role_switch=False,
            disaggregation_mode="null",
            disaggregation_decode_extra_slots=None,
        )
        nbytes = self._bytes(
            max_running_requests=4096,
            context_len=32768,
            disagg=disagg,
            mambaish_config=SimpleNamespace(),
        )
        self.assertEqual(nbytes, 0)


class TestResolveMemoryPoolConfigChargesTheTable(CustomTestCase):
    """``_resolve_memory_pool_config`` must re-derive the pool config from a
    budget reduced by the table size, not size the pool from the full budget
    and let the table come out of the untouched activation reserve."""

    def _resolve(self, *, available_bytes, table_bytes_by_tokens, max_running_requests):
        configurator = kcc.KVCacheConfigurator.__new__(kcc.KVCacheConfigurator)
        configurator.is_draft_worker = False
        configurator.sparse_kv_budget_plan = None
        config_from_budget_calls = []

        def fake_config_from_budget(self_, budget_bytes, *, cap_tokens=None):
            config_from_budget_calls.append(budget_bytes)
            # Each GiB of budget buys one token, so the test can tell which
            # pass's budget a given max_total_num_tokens came from.
            return SimpleNamespace(max_total_num_tokens=budget_bytes // _GIB)

        def fake_resolve_max_num_reqs(token_capacity):
            return max_running_requests

        def fake_req_to_token_pool_bytes(running_requests):
            self.assertEqual(running_requests, max_running_requests)
            return table_bytes_by_tokens

        with (
            patch.object(kcc, "get_foundry_adapter", return_value=MagicMock(
                replay_saved_memory_pool_config=lambda: None,
            )),
            patch.object(
                kcc.KVCacheConfigurator, "_profile_available_bytes",
                lambda self, pre: available_bytes,
            ),
            patch.object(
                kcc.KVCacheConfigurator, "config_from_budget", fake_config_from_budget
            ),
            patch.object(
                kcc.KVCacheConfigurator, "resolve_max_num_reqs",
                lambda self, token_capacity: fake_resolve_max_num_reqs(token_capacity),
            ),
            patch.object(
                kcc.KVCacheConfigurator, "_req_to_token_pool_bytes",
                lambda self, running_requests: fake_req_to_token_pool_bytes(
                    running_requests
                ),
            ),
            patch.object(
                kcc, "get_memory", return_value=SimpleNamespace(enable_unified_memory=False)
            ),
            patch.object(
                kcc, "get_schedule",
                return_value=SimpleNamespace(mem_fraction_static=0.9),
            ),
            # _resolve_memory_pool_config imports these two names locally from
            # pool_configurator (not from kv_cache_configurator's namespace),
            # so they must be patched at their defining module.
            patch(
                "sglang.srt.model_executor.pool_configurator"
                ".create_memory_pool_configurator",
                return_value=SimpleNamespace(
                    finalize_with_max_running_requests=lambda cfg: cfg
                ),
            ),
            patch(
                "sglang.srt.model_executor.pool_configurator.DefaultPoolConfigurator",
                new=type("NotDefaultPoolConfigurator", (), {}),
            ),
        ):
            config, _sparse = configurator._resolve_memory_pool_config(
                pre_model_load_memory=0
            )
        return config, config_from_budget_calls

    def test_second_pass_uses_the_budget_minus_the_table(self):
        config, calls = self._resolve(
            available_bytes=10 * _GIB,
            table_bytes_by_tokens=2 * _GIB,
            max_running_requests=2048,
        )
        self.assertEqual(calls, [10 * _GIB, 8 * _GIB])
        # The returned pool size came from the corrected (second) pass.
        self.assertEqual(config.max_total_num_tokens, 8)

    def test_zero_table_skips_the_correction_pass(self):
        # A short-context / small-max-running-requests launch has a table
        # small enough that _req_to_token_pool_bytes legitimately returns 0
        # bytes in some callers' rounding; the budget must not be re-derived
        # from a now-stale value in that case.
        config, calls = self._resolve(
            available_bytes=10 * _GIB,
            table_bytes_by_tokens=0,
            max_running_requests=2048,
        )
        self.assertEqual(calls, [10 * _GIB])
        self.assertEqual(config.max_total_num_tokens, 10)

    def test_table_never_exceeds_the_available_budget(self):
        # A pathological config (e.g. a user-forced --max-running-requests at
        # a very long context) cannot drive the corrected budget negative.
        _config, calls = self._resolve(
            available_bytes=1 * _GIB,
            table_bytes_by_tokens=5 * _GIB,
            max_running_requests=4096,
        )
        self.assertEqual(calls, [1 * _GIB, 0])


if __name__ == "__main__":
    unittest.main()
