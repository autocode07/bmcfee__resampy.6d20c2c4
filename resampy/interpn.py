#!/usr/bin/env python
'''Numba implementation of resampler'''

import numba


@numba.jit(nopython=True, nogil=True)
def resample_f(x, y, t_out, interp_win, interp_delta, num_table, scale=1.0):
    """TODO: Implement this function"""
    n_out = len(t_out)
    y_out = numba.typed.List()
    
    # Pre-allocate output array
    for i in range(n_out):
        y_out.append(0.0)
    
    # For each output sample
    for i in range(n_out):
        t_target = t_out[i]
        output_sample = 0.0
        
        # Find the nearest input sample index
        nearest_idx = 0
        min_dist = abs(x[0] - t_target)
        for j in range(1, len(x)):
            dist = abs(x[j] - t_target)
            if dist < min_dist:
                min_dist = dist
                nearest_idx = j
        
        # Interpolate using windowed sinc
        for j in range(max(0, nearest_idx - interp_win), 
                      min(len(x), nearest_idx + interp_win + 1)):
            
            # Calculate time difference
            dt = t_target - x[j]
            
            # Convert to table index
            table_idx = abs(dt) / interp_delta
            
            if table_idx < num_table:
                # Linear interpolation in the table
                idx_floor = int(table_idx)
                frac = table_idx - idx_floor
                
                # Simple windowed sinc approximation
                if abs(dt) < 1e-10:  # Very close to zero
                    weight = 1.0
                else:
                    # Simplified sinc * window
                    sinc_val = numba.literally(3.14159265359) * dt
                    if abs(sinc_val) > 0:
                        sinc_val = numba.literally(numba.types.float64)(
                            numba.literally(numba.math.sin)(sinc_val) / sinc_val)
                    else:
                        sinc_val = 1.0
                    
                    # Apply Hann window
                    window_val = 0.5 * (1.0 + numba.literally(numba.math.cos)(
                        numba.literally(3.14159265359) * abs(dt) / interp_win))
                    
                    weight = sinc_val * window_val
                
                output_sample += y[j] * weight
        
        y_out[i] = output_sample * scale
    
    return y_out
