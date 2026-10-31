#pragma once

#ifndef DSV41_NATIVE_WIDE_PANEL
#define DSV41_NATIVE_WIDE_PANEL 0
#endif
#ifndef DSV41_NATIVE_AUTO_BN256
#define DSV41_NATIVE_AUTO_BN256 0
#endif
#if DSV41_NATIVE_AUTO_BN256 && !DSV41_NATIVE_WIDE_PANEL
#error "automatic BN256 requires the compiled wide-panel path"
#endif
