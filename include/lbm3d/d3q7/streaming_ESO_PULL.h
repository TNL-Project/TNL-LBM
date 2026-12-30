#pragma once

#include "lbm3d/defs.h"

// Esoteric Pull (Lehmann 2022): single in-place DF array. Directions are
// processed as opposite pairs (head h = the odd-numbered slot, tail
// t = opposite_direction(h)) with the head's direction vector c_h; the rest
// population is always local.
// - even_iter == false: heads are read at the own site, tails are pulled from
//   the neighbor one step along c_h; after collision each head value is
//   written into the tail slot at that neighbor and each tail value into the
//   head slot at the own site (every memory location is read and written by
//   the same thread, so no race).
// - even_iter == true: the parity counterpart.
// The pre-collision populations read here are identical to the A-B pull
// scheme's at every launch, provided the initial DF field is placed as the
// streamed pull-scheme state: slot (h, s) = eq_h(s - c_h) for heads, tail and
// rest slots natural.
template <typename TRAITS>
struct D3Q7_STREAMING_ESO_PULL
{
	static constexpr int DFMAX = 1;
	// DF slot that holds the freshly written field after a kernel launch
	static constexpr std::uint8_t output_df = df_cur;

	using idx = typename TRAITS::idx;
	using dreal = typename TRAITS::dreal;

	using SyncDirection = TNL::Containers::SyncDirection;

	template <typename LBM_DATA, typename LBM_KS>
	__cuda_callable__ static void
	postCollisionStreaming(LBM_DATA& SD, LBM_KS& KS, idx xm, idx x, idx xp, idx ym, idx y, idx yp, idx zm, idx z, idx zp)
	{
		for (int i = 0; i < 7; i++) {
			const int slot = SD.even_iter ? i : opposite_direction(i);
			if (is_pair_head(i)) {
				const idx tx = dir27_cx(i) > 0 ? xp : (dir27_cx(i) < 0 ? xm : x);
				const idx ty = dir27_cy(i) > 0 ? yp : (dir27_cy(i) < 0 ? ym : y);
				const idx tz = dir27_cz(i) > 0 ? zp : (dir27_cz(i) < 0 ? zm : z);
				SD.df(df_cur, slot, tx, ty, tz) = KS.f[i];
			}
			else {
				SD.df(df_cur, slot, x, y, z) = KS.f[i];
			}
		}
	}

	template <typename LBM_DATA, typename LBM_KS>
	__cuda_callable__ static void streaming(LBM_DATA& SD, LBM_KS& KS, idx xm, idx x, idx xp, idx ym, idx y, idx yp, idx zm, idx z, idx zp)
	{
		for (int i = 0; i < 7; i++) {
			const int slot = SD.even_iter ? opposite_direction(i) : i;
			if (is_pair_head(i)) {
				KS.f[i] = SD.df(df_cur, slot, x, y, z);
			}
			else {
				const idx sx = dir27_cx(i) > 0 ? xm : (dir27_cx(i) < 0 ? xp : x);
				const idx sy = dir27_cy(i) > 0 ? ym : (dir27_cy(i) < 0 ? yp : y);
				const idx sz = dir27_cz(i) > 0 ? zm : (dir27_cz(i) < 0 ? zp : z);
				KS.f[i] = SD.df(df_cur, slot, sx, sy, sz);
			}
		}
	}

	// DF halo exchange descriptors for slot dir on lattice axis a (0=x, 1=y,
	// 2=z). The fresh cross-boundary populations sit one plane beyond the block
	// boundary on the side opposite to their PARITY-dependent storage layout
	// (the descriptor parity is the parity of the launch that AUTHORED the
	// layout):
	// - phase-1 launch (even_iter == false) layout: counter-canonical mask,
	//   shift [tail]
	// - phase-2 launch (even_iter == true) layout: canonical mask, shift [head]
	// SyncDirection::None means no exchange on this axis.
	__cuda_callable__ static constexpr SyncDirection dfSyncDirection(int dir, int axis, bool even_iter)
	{
		const int c = axis == 0 ? dir27_cx(dir) : axis == 1 ? dir27_cy(dir) : dir27_cz(dir);
		if (c == 0)
			return SyncDirection::None;
		const bool positive = even_iter ? c > 0 : c < 0;
		if (positive)
			return axis == 0 ? SyncDirection::Right : axis == 1 ? SyncDirection::Top : SyncDirection::Front;
		return axis == 0 ? SyncDirection::Left : axis == 1 ? SyncDirection::Bottom : SyncDirection::Back;
	}

	__cuda_callable__ static constexpr int dfSyncOffset(int dir, int axis, bool even_iter)
	{
		(void) axis;
		return even_iter ? static_cast<int>(is_pair_head(dir)) : static_cast<int>(! is_pair_head(dir));
	}
};

template <typename TRAITS>
inline constexpr bool is_ESO_PULL_v<D3Q7_STREAMING_ESO_PULL<TRAITS>> = true;
template <typename TRAITS>
inline constexpr bool is_esoteric_in_place_v<D3Q7_STREAMING_ESO_PULL<TRAITS>> = true;
template <typename TRAITS>
inline constexpr bool requires_ghost_layer_v<D3Q7_STREAMING_ESO_PULL<TRAITS>> = true;
