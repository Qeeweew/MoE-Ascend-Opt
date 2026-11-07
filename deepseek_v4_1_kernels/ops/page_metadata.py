"""Device-selected DSpark page metadata; preserve full-context table storage."""

from deepseek_v4_1_kernels.paths import native_library_path
from deepseek_v4_1_kernels.runtime.native import NativeOperator, load_library


class DraftPageMetadata(NativeOperator):
    """Write only pages read by draft SWA; other table entries remain untouched.

    The caller owns a persistent full-context page table. Consumers must use the
    returned lengths and fixed per-request query boundaries: only the final 128
    prefix tokens plus the complete draft block are translated. This does not
    reduce the model context or change the token allocator's physical mapping.
    """

    def __init__(self, *, library=None, device="npu:0"):
        super().__init__(device)
        self.library = load_library(native_library_path(library))

    def __call__(self, req_to_token, full_to_swa, requests, prefix, full_slots,
                 *, cu, lengths, table, slots, routed_rows, block):
        self.library.draft_page_metadata(
            req_to_token, full_to_swa, requests, prefix, full_slots, cu, lengths,
            table, slots, routed_rows, block,
        )
