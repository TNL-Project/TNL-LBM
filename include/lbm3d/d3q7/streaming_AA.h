#pragma once

#include "lbm3d/defs.h"

// A-A pattern
template <typename TRAITS>
struct D3Q7_STREAMING_AA
{
	static constexpr int DFMAX = 1;
	// DF slot that holds the freshly written field after a kernel launch
	static constexpr std::uint8_t output_df = df_cur;

	using idx = typename TRAITS::idx;
	using dreal = typename TRAITS::dreal;

	template <typename LBM_DATA, typename LBM_KS>
	__cuda_callable__ static void
	postCollisionStreaming(LBM_DATA& SD, LBM_KS& KS, idx xm, idx x, idx xp, idx ym, idx y, idx yp, idx zm, idx z, idx zp)
	{
		if (SD.even_iter) {
			// write to the same lattice site, but the opposite DF direction
			for (int i = 0; i < 7; i++)
				SD.df(df_cur, opposite_direction(i), x, y, z) = KS.f[i];
		}
		else {
			// write to the neighboring lattice sites, same DF direction
			for (int i = 0; i < 7; i++) {
				const idx tx = dir27_cx(i) > 0 ? xp : (dir27_cx(i) < 0 ? xm : x);
				const idx ty = dir27_cy(i) > 0 ? yp : (dir27_cy(i) < 0 ? ym : y);
				const idx tz = dir27_cz(i) > 0 ? zp : (dir27_cz(i) < 0 ? zm : z);
				SD.df(df_cur, i, tx, ty, tz) = KS.f[i];
			}
		}
	}

	template <typename LBM_DATA, typename LBM_KS>
	__cuda_callable__ static void streaming(LBM_DATA& SD, LBM_KS& KS, idx xm, idx x, idx xp, idx ym, idx y, idx yp, idx zm, idx z, idx zp)
	{
		if (SD.even_iter) {
			// read from the same lattice site, same DF direction
			for (int i = 0; i < 7; i++)
				KS.f[i] = SD.df(df_cur, i, x, y, z);
		}
		else {
			// read from the neighboring lattice sites, but the opposite DF direction
			for (int i = 0; i < 7; i++) {
				const idx sx = dir27_cx(i) > 0 ? xm : (dir27_cx(i) < 0 ? xp : x);
				const idx sy = dir27_cy(i) > 0 ? ym : (dir27_cy(i) < 0 ? yp : y);
				const idx sz = dir27_cz(i) > 0 ? zm : (dir27_cz(i) < 0 ? zp : z);
				KS.f[i] = SD.df(df_cur, opposite_direction(i), sx, sy, sz);
			}
		}
	}
};

template <typename TRAITS>
inline constexpr bool is_AA_v<D3Q7_STREAMING_AA<TRAITS>> = true;
template <typename TRAITS>
inline constexpr bool twisted_layout_v<D3Q7_STREAMING_AA<TRAITS>> = true;
template <typename TRAITS>
inline constexpr bool requires_ghost_layer_v<D3Q7_STREAMING_AA<TRAITS>> = true;
