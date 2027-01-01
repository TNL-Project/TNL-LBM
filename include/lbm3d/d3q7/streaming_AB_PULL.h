#pragma once

#include "lbm3d/defs.h"

// pull-scheme
template <typename TRAITS>
struct D3Q7_STREAMING_AB_PULL
{
	static constexpr int DFMAX = 2;
	// DF slot that holds the freshly written field after a kernel launch
	static constexpr std::uint8_t output_df = df_out;

	using idx = typename TRAITS::idx;
	using dreal = typename TRAITS::dreal;

	template <typename LBM_DATA, typename LBM_KS>
	__cuda_callable__ static void
	postCollisionStreaming(LBM_DATA& SD, LBM_KS& KS, idx xm, idx x, idx xp, idx ym, idx y, idx yp, idx zm, idx z, idx zp)
	{
		// no streaming actually, write to the (x,y,z) site
		for (int i = 0; i < 7; i++)
			SD.df(df_out, i, x, y, z) = KS.f[i];
	}

	template <typename LBM_DATA, typename LBM_KS>
	__cuda_callable__ static void streaming(LBM_DATA& SD, LBM_KS& KS, idx xm, idx x, idx xp, idx ym, idx y, idx yp, idx zm, idx z, idx zp)
	{
		for (int i = 0; i < 7; i++) {
			const idx sx = dir27_cx(i) > 0 ? xm : (dir27_cx(i) < 0 ? xp : x);
			const idx sy = dir27_cy(i) > 0 ? ym : (dir27_cy(i) < 0 ? yp : y);
			const idx sz = dir27_cz(i) > 0 ? zm : (dir27_cz(i) < 0 ? zp : z);
			KS.f[i] = SD.df(df_cur, i, sx, sy, sz);
		}
	}
};

template <typename TRAITS>
inline constexpr bool is_AB_PULL_v<D3Q7_STREAMING_AB_PULL<TRAITS>> = true;
