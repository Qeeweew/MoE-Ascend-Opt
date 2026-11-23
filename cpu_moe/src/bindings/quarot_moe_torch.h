#pragma once
#include "cpu_moe_torch.h"
#include "quarot_moe.h"

using QuaRotMoEHandle = CpuMoEHandle<quarot_g32::MoE, 64, 4>;
