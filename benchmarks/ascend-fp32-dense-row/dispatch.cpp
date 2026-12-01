#include "ascend_kernels/fp32/kernel.h"

using namespace topk_select_ascend_fp32;

template <bool SortedIndex, bool SortedValue, bool Wide>
void LaunchTier(const TopkSelectArgs &args)
{
    if (args.topk <= 512)
        run_topk_select_kernel<Config{512, SortedIndex, SortedValue, Wide}>(args);
    else if (args.topk <= 1024)
        run_topk_select_kernel<Config{1024, SortedIndex, SortedValue, Wide}>(args);
    else
        run_topk_select_kernel<Config{4096, SortedIndex, SortedValue, Wide}>(args);
}

template <bool Wide>
void LaunchMode(const TopkSelectArgs &args)
{
    if (args.sorted_value) LaunchTier<false, true, Wide>(args);
    else if (args.sorted_index) LaunchTier<true, false, Wide>(args);
    else LaunchTier<false, false, Wide>(args);
}

void LAUNCH_NAME(const TopkSelectArgs &args, bool wide)
{
    if (wide) LaunchMode<true>(args);
    else LaunchMode<false>(args);
}
