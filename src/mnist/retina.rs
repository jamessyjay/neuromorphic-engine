use crate::engine::constants::{
    DOG_CONTRAST_THRESHOLD, DOG_KERNEL_RADIUS, DOG_RESPONSE_NORM, DOG_SIGMA_INNER,
    DOG_SIGMA_OUTER, MNIST_IMG_DIM, MNIST_IMG_PIXELS, MNIST_STIM_TICKS,
};

/// Biological ON/OFF Difference-of-Gaussians (DoG) intensity-to-latency spike encoder.
#[derive(Debug, Clone)]
pub struct DoGRetina {
    width: usize,
    height: usize,
    pool_2x2: bool,
    kernel_radius: isize,
    kernel: Vec<f32>,
}

impl DoGRetina {
    /// Builds a normalized zero-mean 2D DoG retinal filter bank (optionally 2x2 max-pooled).
    pub fn new(pool_2x2: bool) -> Self {
        let r = DOG_KERNEL_RADIUS;
        let ksize = (2 * r + 1) as usize;
        let mut inner = vec![0.0f32; ksize * ksize];
        let mut outer = vec![0.0f32; ksize * ksize];
        let mut sum_in = 0.0f32;
        let mut sum_out = 0.0f32;

        let s1_sq2 = 2.0 * DOG_SIGMA_INNER * DOG_SIGMA_INNER;
        let s2_sq2 = 2.0 * DOG_SIGMA_OUTER * DOG_SIGMA_OUTER;

        for dy in -r..=r {
            for dx in -r..=r {
                let d2 = (dx * dx + dy * dy) as f32;
                let idx = ((dy + r) as usize) * ksize + ((dx + r) as usize);
                let g1 = (-d2 / s1_sq2).exp();
                let g2 = (-d2 / s2_sq2).exp();
                inner[idx] = g1;
                outer[idx] = g2;
                sum_in += g1;
                sum_out += g2;
            }
        }

        // Normalize each Gaussian independently so flat regions produce zero DoG response.
        let mut kernel = vec![0.0f32; ksize * ksize];
        for i in 0..kernel.len() {
            kernel[i] = (inner[i] / sum_in) - (outer[i] / sum_out);
        }

        let (width, height) = if pool_2x2 {
            (MNIST_IMG_DIM / 2, MNIST_IMG_DIM / 2)
        } else {
            (MNIST_IMG_DIM, MNIST_IMG_DIM)
        };

        Self {
            width,
            height,
            pool_2x2,
            kernel_radius: r,
            kernel,
        }
    }

    /// Spatial width of each ON/OFF channel map.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Spatial height of each ON/OFF channel map.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Total ON + OFF retinal ganglion output neurons (2 * width * height).
    pub fn num_channels(&self) -> usize {
        self.width * self.height * 2
    }

    /// Encodes a 28x28 normalized image into ON+OFF firing ticks in `1..=MNIST_STIM_TICKS` (0 = silent).
    pub fn encode_latencies(&self, image: &[f32]) -> Vec<u8> {
        let mut latencies = vec![0u8; self.num_channels()];
        if image.len() != MNIST_IMG_PIXELS {
            return latencies;
        }

        let mut on_full = [0.0f32; MNIST_IMG_PIXELS];
        let mut off_full = [0.0f32; MNIST_IMG_PIXELS];
        let r = self.kernel_radius;
        let ksize = (2 * r + 1) as usize;
        let img_dim_i = MNIST_IMG_DIM as isize;

        for y in 0..MNIST_IMG_DIM {
            for x in 0..MNIST_IMG_DIM {
                let mut acc = 0.0f32;
                for dy in -r..=r {
                    let sy = y as isize + dy;
                    if sy < 0 || sy >= img_dim_i {
                        continue;
                    }
                    let k_row = ((dy + r) as usize) * ksize;
                    let i_row = (sy as usize) * MNIST_IMG_DIM;
                    for dx in -r..=r {
                        let sx = x as isize + dx;
                        if sx < 0 || sx >= img_dim_i {
                            continue;
                        }
                        acc += image[i_row + (sx as usize)] * self.kernel[k_row + ((dx + r) as usize)];
                    }
                }
                let p = y * MNIST_IMG_DIM + x;
                if acc > 0.0 {
                    on_full[p] = acc;
                } else {
                    off_full[p] = -acc;
                }
            }
        }

        let channel_size = self.width * self.height;
        let map_response_to_tick = |resp: f32| -> u8 {
            if resp < DOG_CONTRAST_THRESHOLD || !resp.is_finite() {
                return 0;
            }
            let span = (DOG_RESPONSE_NORM - DOG_CONTRAST_THRESHOLD).max(1e-4);
            let norm = ((resp - DOG_CONTRAST_THRESHOLD) / span).clamp(0.0, 1.0);
            let tick = 1.0 + (1.0 - norm) * ((MNIST_STIM_TICKS - 1) as f32);
            tick.round().clamp(1.0, MNIST_STIM_TICKS as f32) as u8
        };

        if self.pool_2x2 {
            for py in 0..self.height {
                for px in 0..self.width {
                    let mut max_on = 0.0f32;
                    let mut max_off = 0.0f32;
                    for sy in 0..2 {
                        for sx in 0..2 {
                            let idx = (py * 2 + sy) * MNIST_IMG_DIM + (px * 2 + sx);
                            max_on = max_on.max(on_full[idx]);
                            max_off = max_off.max(off_full[idx]);
                        }
                    }
                    let out_idx = py * self.width + px;
                    latencies[out_idx] = map_response_to_tick(max_on);
                    latencies[channel_size + out_idx] = map_response_to_tick(max_off);
                }
            }
        } else {
            for i in 0..MNIST_IMG_PIXELS {
                latencies[i] = map_response_to_tick(on_full[i]);
                latencies[channel_size + i] = map_response_to_tick(off_full[i]);
            }
        }

        latencies
    }
}
