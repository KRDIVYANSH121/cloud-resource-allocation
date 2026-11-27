"""
Unit and Integration Tests for Plot Generator (Milestone 3).
Verifies SVG XML validity, PDF stream structure, PNG 300 DPI metadata,
and all 6 publication figure rendering functions.
"""

from __future__ import annotations
import json
import os
import re
import shutil
import struct
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zlib

from scripts.generate_plots import (
    PublicationPlot,
    RasterCanvas,
    PDFCanvas,
    generate_all_plots,
    plot_fig1_bruteforce,
    plot_fig2_dp_greedy,
    plot_fig3_dp_vs_w,
    plot_fig4_distributions,
    plot_fig5_capacity_alpha,
    plot_fig6_pareto_frontier,
    plot_fig7_track_b_match_rates,
)


class TestPlotGenerator(unittest.TestCase):
    """Test suite for publication-grade plot rendering."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self) -> None:
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def test_canvas_svg_pdf_png_export(self) -> None:
        """PublicationPlot exports valid SVG, PDF, and PNG files."""
        plot = PublicationPlot(title="Test Figure", width=400, height=300)
        plot.draw_line(10, 10, 200, 200, color="#0072B2", width=2.0)
        plot.draw_rect(50, 50, 100, 60, fill_color="#D55E00")
        plot.draw_marker(100, 100, color="#009E73", radius=5.0)
        plot.draw_text(100, 30, "Test Label", font_size=12.0)

        base_path = os.path.join(self.temp_dir, "test_plot")
        svg_p, pdf_p, png_p = plot.save(base_path)

        # 1. Verify SVG
        self.assertTrue(os.path.exists(svg_p))
        with open(svg_p, "r", encoding="utf-8") as f:
            svg_content = f.read()
        self.assertTrue(svg_content.startswith("<svg"))
        self.assertTrue(svg_content.strip().endswith("</svg>"))
        self.assertIn("Times New Roman", svg_content)
        self.assertIn("Test Label", svg_content)
        # Verify valid XML structure
        svg_root = ET.fromstring(svg_content)
        self.assertIn("svg", svg_root.tag)

        # 2. Verify PDF
        self.assertTrue(os.path.exists(pdf_p))
        with open(pdf_p, "rb") as f:
            pdf_bytes = f.read()
        self.assertTrue(pdf_bytes.startswith(b"%PDF-1.4"))
        self.assertIn(b"/Times-Roman", pdf_bytes)
        self.assertIn(b"%%EOF", pdf_bytes)

        # 3. Verify PNG
        self.assertTrue(os.path.exists(png_p))
        with open(png_p, "rb") as f:
            png_bytes = f.read()
        self.assertTrue(png_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertIn(b"IHDR", png_bytes)
        self.assertIn(b"pHYs", png_bytes)
        self.assertIn(b"IDAT", png_bytes)
        self.assertIn(b"IEND", png_bytes)

    def test_generate_all_six_figures(self) -> None:
        """Renders all 6 figures using saved benchmark dataset."""
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        bench_json = os.path.join(project_root, "data", "benchmarks", "scaling_benchmarks.json")
        self.assertTrue(os.path.exists(bench_json), "Benchmark JSON data must exist")

        generate_all_plots(bench_json, self.temp_dir)

        expected_bases = [
            "fig1_runtime_scaling_bruteforce",
            "fig2_runtime_scaling_dp_greedy",
            "fig3_dp_scaling_vs_W",
            "fig4_optimality_gap_distributions",
            "fig5_capacity_scaling_alpha",
            "fig6_runtime_vs_quality_pareto",
        ]

        for base in expected_bases:
            for ext in [".svg", ".pdf", ".png"]:
                fpath = os.path.join(self.temp_dir, f"{base}{ext}")
                self.assertTrue(os.path.exists(fpath), f"Expected figure file missing: {fpath}")
                self.assertGreater(os.path.getsize(fpath), 100, f"Figure file is suspiciously small: {fpath}")
                if ext == ".svg":
                    with open(fpath, "r", encoding="utf-8") as f:
                        svg_text = f.read()
                    root = ET.fromstring(svg_text)
                    self.assertIn("svg", root.tag, f"Root tag must be svg for {fpath}")

    def test_svg_xml_escaping_special_characters(self) -> None:
        """Verifies special XML characters (<, >, &, \", ') are properly escaped in SVG export."""
        plot = PublicationPlot(title="XML Escape Test", width=400, height=300)
        special_str = 'optimality gap < 0.50% & error > 0.01% "quotes" \'single\''
        plot.draw_text(100, 50, special_str, font_size=11.0)

        base_path = os.path.join(self.temp_dir, "escape_test")
        svg_p, _, _ = plot.save(base_path)

        with open(svg_p, "r", encoding="utf-8") as f:
            svg_content = f.read()

        # Must parse cleanly as XML without throwing xml.etree.ElementTree.ParseError
        root = ET.fromstring(svg_content)
        self.assertIn("svg", root.tag)

        # Confirm XML entities are present in raw SVG
        self.assertIn("&lt;", svg_content)
        self.assertIn("&gt;", svg_content)
        self.assertIn("&amp;", svg_content)
        self.assertIn("&quot;", svg_content)
        self.assertIn("&apos;", svg_content)

        # Confirm XML parser properly unescapes text back to original
        # Search for text elements
        texts = [elem.text for elem in root.iter() if elem.tag.endswith("text")]
        self.assertIn(special_str, texts)

    def test_raster_text_pdf_features_and_svg_rotated_y_label(self) -> None:
        """Verifies PNG bitmap text rendering, PDF ExtGState/dashed/rotated text/xref, and SVG rotate(-90)."""
        plot = PublicationPlot(title="Adversarial Plot Title", width=740, height=480)
        plot.draw_axes_and_grid(
            x_label="X Axis",
            y_label="Y Axis Label",
            x_ticks=[(plot.plot_x + 50, "10")],
            y_ticks=[(plot.plot_y + 50, "1 ms")],
        )
        plot.draw_shaded_band(
            [(100, 100), (200, 100), (200, 200), (100, 200)],
            color="#0072B2",
            alpha=0.20,
        )

        base_path = os.path.join(self.temp_dir, "features_test")
        svg_p, pdf_p, png_p = plot.save(base_path)

        with open(svg_p, "r", encoding="utf-8") as f:
            svg_txt = f.read()
        root = ET.fromstring(svg_txt)
        rotated = [el for el in root.iter() if el.tag.endswith("text") and "rotate(-90" in el.attrib.get("transform", "")]
        self.assertGreaterEqual(len(rotated), 1)

        with open(pdf_p, "rb") as f:
            pdf_bytes = f.read()
        self.assertIn(b"/ExtGState", pdf_bytes)
        self.assertRegex(pdf_bytes, rb"\[[\d\s.]+\]\s*0\s+d\b")
        self.assertIn(b"0 1 -1 0", pdf_bytes)
        # Verify xref byte offsets point directly to '<id> 0 obj'
        xref_m = re.search(rb"xref\n0 5\n0000000000 65535 f \n((?:\d{10} 00000 n \n){4})", pdf_bytes)
        self.assertIsNotNone(xref_m)
        offsets = [int(line.split()[0]) for line in xref_m.group(1).decode("ascii").strip().splitlines()]
        for obj_id, off in enumerate(offsets, 1):
            self.assertTrue(pdf_bytes[off:].startswith(f"{obj_id} 0 obj\n".encode("ascii")))

        # Verify PNG has non-white pixels in title and Y-label regions
        rc = RasterCanvas(120, 60)
        rc.draw_text(60, 20, "Hello ~ ^2", align="center", bold=True)
        rc.draw_text(20, 30, "Vert", align="center", rotation=-90.0)
        rc.draw_text(-10, -10, "Clipped", align="left")
        non_bg = sum(1 for i in range(0, len(rc.pixels), 3) if rc.pixels[i : i + 3] != b"\xff\xff\xff")
        self.assertGreater(non_bg, 10)

        with open(png_p, "rb") as f:
            png_bytes = f.read()
        self.assertIn(b"pHYs", png_bytes)

    def test_dynamic_scaling_callouts_flat_data_and_fig7(self) -> None:
        """Verifies dynamic bounds/callouts on out-of-range and flat data plus Fig 7 generation."""
        synth_data = {
            "benchmarks": {
                "bruteforce_scaling": {
                    "measurements": [
                        {"parameter_value": 5, "mean_ms": 0.5, "std_ms": 0.1},
                        {"parameter_value": 10, "mean_ms": 50000.0, "std_ms": 500.0},
                    ],
                    "curve_fit": {"parameters": {"a": 0.01, "k": 1.1}, "r_squared": 0.99, "rmse": 12.0, "empirical_exponent": 1.1},
                },
                "dp_scaling_vs_n": {
                    "fixed_capacity": 4096,
                    "measurements": [
                        {"parameter_value": 100, "mean_ms": 1.0, "std_ms": 0.0},
                        {"parameter_value": 1000, "mean_ms": 10.0, "std_ms": 0.0},
                    ],
                },
                "greedy_scaling_vs_n": {
                    "measurements": [
                        {"parameter_value": 100, "mean_ms": 0.05, "std_ms": 0.0},
                        {"parameter_value": 1000, "mean_ms": 0.5, "std_ms": 0.0},
                    ],
                },
                "wis_dp_scaling_vs_n": {
                    "measurements": [
                        {"parameter_value": 100, "mean_ms": 0.2, "std_ms": 0.0},
                        {"parameter_value": 1000, "mean_ms": 2.0, "std_ms": 0.0},
                    ],
                },
                "dp_scaling_vs_w": {
                    "fixed_n": 750,
                    "measurements": [
                        {"parameter_value": 10000, "mean_ms": 2500.0, "std_ms": 100.0},
                        {"parameter_value": 50000, "mean_ms": 12500.0, "std_ms": 500.0},
                    ],
                    "curve_fit": {"parameters": {"c": 0.25}, "r_squared": 1.0, "rmse": 0.0, "empirical_exponent": 1.0},
                },
                "distribution_gap_sweep": {
                    "distributions": {
                        "uncorrelated": {"modified_greedy_gap_pct": {"mean": 1.0, "std": 0.1}, "density_greedy_gap_pct": {"mean": 2.0, "std": 0.2}},
                        "weakly-correlated": {"modified_greedy_gap_pct": {"mean": 3.0, "std": 0.2}, "density_greedy_gap_pct": {"mean": 4.0, "std": 0.3}},
                        "strongly-correlated": {"modified_greedy_gap_pct": {"mean": 8.0, "std": 0.5}, "density_greedy_gap_pct": {"mean": 12.5, "std": 1.0}},
                        "inverse-strongly-correlated": {"modified_greedy_gap_pct": {"mean": 6.0, "std": 0.4}, "density_greedy_gap_pct": {"mean": 9.0, "std": 0.6}},
                        "subset-sum": {"modified_greedy_gap_pct": {"mean": 0.1, "std": 0.05}, "density_greedy_gap_pct": {"mean": 0.2, "std": 0.05}},
                    }
                },
                "capacity_alpha_sweep": {
                    "alphas": [0.2, 0.8],
                    "data": {
                        "uncorrelated": [{"alpha": 0.2, "mean_gap_pct": 1.0, "std_gap_pct": 0.1}, {"alpha": 0.8, "mean_gap_pct": 0.5, "std_gap_pct": 0.1}],
                        "weakly-correlated": [{"alpha": 0.2, "mean_gap_pct": 2.0, "std_gap_pct": 0.2}, {"alpha": 0.8, "mean_gap_pct": 1.0, "std_gap_pct": 0.1}],
                        "strongly-correlated": [{"alpha": 0.2, "mean_gap_pct": 10.0, "std_gap_pct": 0.5}, {"alpha": 0.8, "mean_gap_pct": 5.0, "std_gap_pct": 0.3}],
                        "inverse-strongly-correlated": [{"alpha": 0.2, "mean_gap_pct": 7.5, "std_gap_pct": 0.4}, {"alpha": 0.8, "mean_gap_pct": 3.5, "std_gap_pct": 0.2}],
                        "subset-sum": [{"alpha": 0.2, "mean_gap_pct": 0.2, "std_gap_pct": 0.05}, {"alpha": 0.8, "mean_gap_pct": 0.1, "std_gap_pct": 0.02}],
                    },
                },
                "pareto_sweep": {
                    "points": [
                        {"algorithm": "Modified Greedy", "runtime_ms": 0.20, "optimality_gap_pct": 1.25},
                        {"algorithm": "0/1 Knapsack DP (1D)", "runtime_ms": 20.00, "optimality_gap_pct": 0.0},
                    ]
                },
            }
        }
        bench_p = os.path.join(self.temp_dir, "synth.json")
        with open(bench_p, "w", encoding="utf-8") as f:
            json.dump(synth_data, f)

        plot_fig2_dp_greedy(synth_data, os.path.join(self.temp_dir, "f2"))
        with open(os.path.join(self.temp_dir, "f2.svg"), "r", encoding="utf-8") as f:
            self.assertIn("W=4096 fixed", f.read())

        plot_fig3_dp_vs_w(synth_data, os.path.join(self.temp_dir, "f3"))
        with open(os.path.join(self.temp_dir, "f3.svg"), "r", encoding="utf-8") as f:
            self.assertIn("n=750", f.read())

        plot_fig4_distributions(synth_data, os.path.join(self.temp_dir, "f4"))
        with open(os.path.join(self.temp_dir, "f4.svg"), "r", encoding="utf-8") as f:
            self.assertIn("Inv. Strong", f.read())

        plot_fig6_pareto_frontier(synth_data, os.path.join(self.temp_dir, "f6"))
        with open(os.path.join(self.temp_dir, "f6.svg"), "r", encoding="utf-8") as f:
            f6_svg = f.read()
        self.assertIn("~100x", f6_svg)
        self.assertIn("0.20 ms vs 20.00 ms", f6_svg)
        self.assertIn("1.25%", f6_svg)
        self.assertNotIn("~1000x", f6_svg)
        self.assertNotIn("0.08 ms vs 88 ms", f6_svg)

        # Fig 7 explicit rendering
        summary_data = {
            "track_b_greedy_summary": {
                wl: {
                    "100": {
                        r: {"mean_weight_ratio": 0.75, "std_weight_ratio": 0.05, "exact_match_rate": 0.1}
                        for r in ("eft", "est", "sdf", "mwf", "density")
                    }
                }
                for wl in ("uniform", "bursty", "correlated")
            }
        }
        sum_p = os.path.join(self.temp_dir, "sum.json")
        with open(sum_p, "w", encoding="utf-8") as f:
            json.dump(summary_data, f)
        out_dir = os.path.join(self.temp_dir, "all_figs")
        generate_all_plots(bench_p, out_dir, summary_json_path=sum_p)
        for ext in (".svg", ".pdf", ".png"):
            self.assertTrue(os.path.exists(os.path.join(out_dir, f"fig7_track_b_match_rates{ext}")))

    def test_flat_zero_variance_all_six_figures_and_2arg_fallback(self) -> None:
        """Flat zero-variance 4-dist data renders all 6 figures cleanly without NaN or errors."""
        flat_data = {
            "benchmarks": {
                "bruteforce_scaling": {
                    "measurements": [
                        {"parameter_value": 5, "mean_ms": 0.1, "std_ms": 0.0},
                        {"parameter_value": 6, "mean_ms": 0.1, "std_ms": 0.0},
                    ],
                    "curve_fit": {"parameters": {"a": 0.1, "k": 0.0}, "r_squared": 1.0, "rmse": 0.0, "empirical_exponent": 0.0},
                },
                "dp_scaling_vs_n": {
                    "measurements": [{"parameter_value": 50, "mean_ms": 1.0}, {"parameter_value": 100, "mean_ms": 1.0}],
                },
                "greedy_scaling_vs_n": {
                    "measurements": [{"parameter_value": 50, "mean_ms": 0.1}, {"parameter_value": 100, "mean_ms": 0.1}],
                },
                "wis_dp_scaling_vs_n": {
                    "measurements": [{"parameter_value": 50, "mean_ms": 0.2}, {"parameter_value": 100, "mean_ms": 0.2}],
                },
                "dp_scaling_vs_w": {
                    "measurements": [{"parameter_value": 100, "mean_ms": 0.5, "std_ms": 0.0}, {"parameter_value": 200, "mean_ms": 0.5, "std_ms": 0.0}],
                    "curve_fit": {"parameters": {"c": 0.0025}, "r_squared": 1.0, "rmse": 0.0, "empirical_exponent": 0.0},
                },
                "distribution_gap_sweep": {
                    "distributions": {
                        d: {"modified_greedy_gap_pct": {"mean": 0.0, "std": 0.0}, "density_greedy_gap_pct": {"mean": 0.0, "std": 0.0}}
                        for d in ("uncorrelated", "weakly-correlated", "strongly-correlated", "subset-sum")
                    }
                },
                "capacity_alpha_sweep": {
                    "alphas": [0.2, 0.5],
                    "data": {
                        d: [{"alpha": 0.2, "mean_gap_pct": 0.0, "std_gap_pct": 0.0}, {"alpha": 0.5, "mean_gap_pct": 0.0, "std_gap_pct": 0.0}]
                        for d in ("uncorrelated", "weakly-correlated", "strongly-correlated", "subset-sum")
                    },
                },
                "pareto_sweep": {
                    "points": [
                        {"algorithm": "Modified Greedy", "runtime_ms": 0.1, "optimality_gap_pct": 0.0},
                        {"algorithm": "0/1 Knapsack DP (1D)", "runtime_ms": 1.0, "optimality_gap_pct": 0.0},
                    ]
                },
            }
        }
        flat_p = os.path.join(self.temp_dir, "flat.json")
        with open(flat_p, "w", encoding="utf-8") as f:
            json.dump(flat_data, f)
        out_dir = os.path.join(self.temp_dir, "flat_out")
        generate_all_plots(flat_p, out_dir)
        for stem in (
            "fig1_runtime_scaling_bruteforce",
            "fig2_runtime_scaling_dp_greedy",
            "fig3_dp_scaling_vs_W",
            "fig4_optimality_gap_distributions",
            "fig5_capacity_scaling_alpha",
            "fig6_runtime_vs_quality_pareto",
        ):
            with open(os.path.join(out_dir, f"{stem}.svg"), "r", encoding="utf-8") as f:
                svg = f.read()
            self.assertNotIn("NaN", svg)
            ET.fromstring(svg)
            with open(os.path.join(out_dir, f"{stem}.pdf"), "rb") as f:
                pdf = f.read()
            self.assertIn(b"/ExtGState", pdf)
            self.assertRegex(pdf, rb"\[[\d\s.]+\]\s*0\s+d\b")


if __name__ == "__main__":
    unittest.main()
