use nalgebra::{
    matrix, vector, Const, DMatrix, DVector, Isometry3, Matrix2, Matrix2x3, Matrix3, Matrix4,
    Rotation3, Vector3,
};

fn assert_close(a: f64, b: f64, eps: f64) {
    assert!(
        (a - b).abs() <= eps,
        "expected {a} ≈ {b} (diff {}, eps {eps})",
        (a - b).abs()
    );
}

#[test]
fn static_matrices_vectors_rotations_and_reshape() {
    let a = Matrix3::new(1.0_f64, 2.0, 3.0, 0.0, 1.0, 4.0, 5.0, 6.0, 0.0);
    let b = vector![1.0_f64, 2.0, 3.0];
    let prod = a * b;
    assert_eq!(prod, Vector3::new(14.0, 14.0, 17.0));

    let inv = a.try_inverse().expect("invertible 3x3");
    let eye = a * inv;
    for r in 0..3 {
        for c in 0..3 {
            let expected = if r == c { 1.0 } else { 0.0 };
            assert_close(eye[(r, c)], expected, 1e-12);
        }
    }

    let rot = Rotation3::from_axis_angle(&Vector3::z_axis(), core::f64::consts::FRAC_PI_2);
    let rotated = rot * Vector3::new(1.0, 0.0, 2.0);
    assert_close(rotated.x, 0.0, 1e-12);
    assert_close(rotated.y, 1.0, 1e-12);
    assert_close(rotated.z, 2.0, 1e-12);

    let iso = Isometry3::translation(10.0, -5.0, 2.0)
        * Isometry3::rotation(Vector3::z() * core::f64::consts::FRAC_PI_2);
    let p = iso.transform_point(&nalgebra::Point3::new(1.0, 0.0, 0.0));
    assert_close(p.x, 10.0, 1e-12);
    assert_close(p.y, -4.0, 1e-12);
    assert_close(p.z, 2.0, 1e-12);

    // Nested-array equal-size reshape (`ArrayStorage::reshape_generic`: `[[f64; 2]; 3] -> [[f64; 3]; 2]`).
    let m23 = Matrix2x3::new(1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0);
    let m32 = m23.reshape_generic(Const::<3>, Const::<2>);
    assert_eq!(m32.as_slice(), m23.as_slice());
    assert_eq!(m32[(0, 0)], 1.0);
    assert_eq!(m32[(1, 0)], 4.0);
    assert_eq!(m32[(2, 1)], 6.0);

    let m4 = Matrix4::<f32>::new_scaling(2.0);
    assert_eq!(m4.determinant(), 8.0);
}

#[test]
fn dynamic_matrix_blas_lu_qr_cholesky_eigen_schur() {
    // 10x10 dynamic f64 & f32 multiplication exercises `matrixmultiply` (dgemm/sgemm via TypeId dispatch).
    let n = 10;
    let a = DMatrix::from_fn(n, n, |r, c| ((r * 3 + c + 1) % 7) as f64);
    let b = DMatrix::from_fn(n, n, |r, c| ((r + c * 5 + 2) % 9) as f64);
    let c = &a * &b;
    for r in 0..n {
        for col in 0..n {
            let mut sum = 0.0;
            for k in 0..n {
                sum += a[(r, k)] * b[(k, col)];
            }
            assert_close(c[(r, col)], sum, 1e-10);
        }
    }

    let af = DMatrix::from_fn(n, n, |r, c| ((r * 2 + c + 1) % 5) as f32);
    let bf = DMatrix::from_fn(n, n, |r, c| ((r + c * 3 + 1) % 6) as f32);
    let cf = &af * &bf;
    let mut sum_f32 = 0.0_f32;
    for k in 0..n {
        sum_f32 += af[(0, k)] * bf[(k, 0)];
    }
    assert_close(f64::from(cf[(0, 0)]), f64::from(sum_f32), 1e-4);

    // LU solve
    let sys = matrix![
        4.0_f64, 1.0, 2.0;
        1.0, 5.0, 1.0;
        2.0, 1.0, 6.0
    ];
    let rhs = vector![7.0_f64, 8.0, 9.0];
    let sol = sys.lu().solve(&rhs).expect("LU solve");
    let check = sys * sol;
    for i in 0..3 {
        assert_close(check[i], rhs[i], 1e-12);
    }

    // Cholesky on SPD matrix
    let chol = sys.cholesky().expect("SPD");
    let l = chol.l();
    let recon = l * l.transpose();
    for r in 0..3 {
        for col in 0..3 {
            assert_close(recon[(r, col)], sys[(r, col)], 1e-12);
        }
    }

    // QR
    let qr = sys.qr();
    let qr_recon = qr.q() * qr.r();
    for r in 0..3 {
        for col in 0..3 {
            assert_close(qr_recon[(r, col)], sys[(r, col)], 1e-12);
        }
    }

    // SymmetricEigen
    let eig = sys.symmetric_eigen();
    assert!(eig.eigenvalues.iter().all(|&v| v > 0.0));
    let eig_recon =
        eig.eigenvectors * Matrix3::from_diagonal(&eig.eigenvalues) * eig.eigenvectors.transpose();
    for r in 0..3 {
        for col in 0..3 {
            assert_close(eig_recon[(r, col)], sys[(r, col)], 1e-11);
        }
    }

    // Schur on dynamic matrix
    let dyn_sys = DMatrix::from_row_slice(3, 3, &[4.0_f64, 1.0, 2.0, 1.0, 5.0, 1.0, 2.0, 1.0, 6.0]);
    let schur = dyn_sys.clone().schur();
    let (q, t) = schur.unpack();
    let schur_recon = &q * &t * q.transpose();
    for r in 0..3 {
        for col in 0..3 {
            assert_close(schur_recon[(r, col)], dyn_sys[(r, col)], 1e-11);
        }
    }
    let dv = DVector::from_vec(vec![7.0_f64, 8.0, 9.0]);
    let dsol = dyn_sys.lu().solve(&dv).expect("dynamic LU solve");
    for i in 0..3 {
        assert_close(dsol[i], sol[i], 1e-12);
    }
}

#[test]
fn svd_static_2x2_3x3_and_dynamic() {
    let m2 = Matrix2::new(3.0_f64, 1.0, 1.0, 3.0);
    let svd2 = m2.svd(true, true);
    let recon2 = svd2.recompose().expect("recompose 2x2");
    for r in 0..2 {
        for c in 0..2 {
            assert_close(recon2[(r, c)], m2[(r, c)], 1e-11);
        }
    }
    assert_close(svd2.singular_values[0], 4.0, 1e-11);
    assert_close(svd2.singular_values[1], 2.0, 1e-11);

    let m3 = Matrix3::new(1.0_f64, 2.0, 0.0, 0.0, 3.0, 4.0, 5.0, 0.0, 6.0);
    let svd3 = m3.svd(true, true);
    let recon3 = svd3.recompose().expect("recompose 3x3");
    for r in 0..3 {
        for c in 0..3 {
            assert_close(recon3[(r, c)], m3[(r, c)], 1e-11);
        }
    }

    let dm = DMatrix::from_row_slice(
        4,
        3,
        &[
            1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 2.0, 1.0, 3.0,
        ],
    );
    let dsvd = dm.clone().svd(true, true);
    let drecon = dsvd.recompose().expect("recompose 4x3");
    for r in 0..4 {
        for c in 0..3 {
            assert_close(drecon[(r, c)], dm[(r, c)], 1e-10);
        }
    }
}
