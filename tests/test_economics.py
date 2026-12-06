from dataclasses import replace
import unittest
import numpy as np
import pandas as pd
from besslab.core import Battery
from besslab.economics import Costs, capital_cost, project_cashflows, evaluate_economics


class EconomicsTests(unittest.TestCase):
    def test_units_and_zero_rate_hand_calculation(self):
        b = Battery(capacity_mwh=40, power_mw=10)
        c = Costs(pack_aud_kwh=1, balance_of_plant_aud_kw=2, site_connection_aud=100,
                  fixed_om_fraction=0.01, variable_om_aud_mwh=2, project_years=2,
                  discount_rate=0, availability=1, calendar_fade=0, decommission_fraction=0)
        self.assertEqual(capital_cost(c, b), 60100)
        summary, flows = project_cashflows(10000, 100, 0, c, b)
        self.assertAlmostEqual(summary["npv_aud"], -60100+2*(10000-200-601))
        self.assertAlmostEqual(summary["equivalent_annual_value_aud"], summary["npv_aud"]/2)
        self.assertEqual(summary["replacement_count"], 0)
        np.testing.assert_allclose(flows.service_factor, 1)

    def test_replacement_timing_and_discount(self):
        c = Costs(pack_aud_kwh=1, balance_of_plant_aud_kw=0, fixed_om_fraction=0,
                  variable_om_aud_mwh=0, project_years=3, discount_rate=0.1, availability=1,
                  calendar_fade=0.1, replacement_pack_fraction=0.5, decommission_fraction=0)
        summary, flows = project_cashflows(0, 0, 0, c)
        self.assertEqual(summary["replacement_count"], 1)
        np.testing.assert_allclose(flows.soh_start, [1, 0.9, 1])
        self.assertAlmostEqual(summary["npv_aud"], -40000-20000/1.1**2)
        short, _ = project_cashflows(0, 0, 0, replace(c, project_years=2))
        self.assertEqual(short["replacement_count"], 0)

    def test_fade_cycle_accounting_and_capex_sensitivity(self):
        c = Costs()
        summary, flows = project_cashflows(500000, 10000, 200, c)
        np.testing.assert_allclose(flows.soh_start-flows.soh_end,
                                   c.calendar_fade+(1-c.replacement_soh)*flows.efc/c.cycle_life_efc, atol=1e-12)
        high, _ = project_cashflows(500000, 10000, 200, replace(c, pack_aud_kwh=548))
        self.assertLess(high["npv_aud"], summary["npv_aud"])
        # Required annual support closes the NPV gap using end-of-year payments.
        annuity = sum(1/1.08**y for y in range(1, 16))
        self.assertAlmostEqual(summary["npv_aud"]+summary["required_extra_annual_revenue_aud"]*annuity, 0, places=6)

    def test_rejects_invalid_inputs(self):
        for kwargs in [dict(project_years=1.5), dict(cycle_life_efc=0), dict(discount_rate=-0.1),
                       dict(availability=1.1), dict(pack_aud_kwh=float("nan"))]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Costs(**kwargs)
        with self.assertRaises(ValueError):
            project_cashflows(1, -1, 1)

    def test_legacy_wear_proxy_is_not_double_counted(self):
        annual = pd.DataFrame(dict(strategy=["example"], year=[2023], revenue_aud=[100000],
                                   net_aud=[90000], throughput_mwh=[1000], efc=[20]))
        first = evaluate_economics(annual)
        annual["net_aud"] = -9999999
        second = evaluate_economics(annual)
        np.testing.assert_allclose(first.npv_aud, second.npv_aud)
