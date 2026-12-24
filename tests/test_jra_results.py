import unittest
from unittest.mock import Mock, patch

from bs4 import BeautifulSoup

from jra_results import JRA_RESULT_URL, JraPayoutClient, parse_jra_payouts


def result_html(payouts, extra="", date="2026年11月8日（日曜） 5回京都2日", number=12):
    return f'''<div id="race_result"><div class="race_result_unit">
      <div class="race_header"><div class="date">{date}</div>
      <div class="race_number"><img alt="{number}レース"></div></div>
      {extra}<div class="refund_area"><div class="refund_unit"><ul>{payouts}</ul></div>
      <div class="caution"><ul><li><span>・</span><span>勝馬投票に的中された方がいない場合、
      その投票法に投票された方全員に「<a>特払い</a>」をいたします。</span></li></ul></div>
      </div></div></div>'''


def payout(css_class, *entries):
    lines = "".join(f'<div class="line"><div class="num">{combo}</div>'
                    f'<div class="yen">{value}<span>円</span></div></div>' for combo, value in entries)
    return f'<li class="{css_class}"><dl><dd>{lines}</dd></dl></li>'


class JraResultTests(unittest.TestCase):
    def parse(self, html):
        return parse_jra_payouts("202608050212", "2026-11-08", BeautifulSoup(html, "html.parser"))

    def test_all_types_order_and_multiple_winners(self):
        html = result_html("".join([
            payout("win", ("12", "5,730"), ("18", "1,200")),
            payout("place", ("12", "960"), ("18", "300"), ("5", "160")),
            payout("wakuren", ("8-6", "1,720")), payout("umaren", ("18-12", "15,200")),
            payout("wide", ("12-18", "4,190"), ("5-12", "3,660"), ("18-5", "870")),
            payout("umatan", ("18-12", "43,640")), payout("trio", ("18-5-12", "21,140")),
            payout("tierce", ("12-18-5", "261,000")),
        ]))
        self.assertEqual(self.parse(html), {
            "単勝": [((12,), 5730), ((18,), 1200)],
            "複勝": [((12,), 960), ((18,), 300), ((5,), 160)],
            "枠連": [((6, 8), 1720)], "馬連": [((12, 18), 15200)],
            "ワイド": [((12, 18), 4190), ((5, 12), 3660), ((5, 18), 870)],
            "馬単": [((18, 12), 43640)], "3連複": [((5, 12, 18), 21140)],
            "3連単": [((12, 18, 5), 261000)],
        })

    def test_missing_results_and_malformed_rows_are_not_losses(self):
        for html in ("<html>未公開</html>", result_html(""),
                     result_html(payout("wide", ("5", "870"))),
                     result_html(payout("win", ("0", "120"))),
                     result_html(payout("win", ("12", "5,730"), ("18", "未確定"))),
                     result_html('<li class="win"><div class="line"><div class="num">12</div></div></li>')):
            with self.subTest(html=html), self.assertRaises(ValueError):
                self.parse(html)

    def test_actual_refunds_and_special_payouts_remain_pending(self):
        for extra in ("<p>返還 3番</p>", '<td class="place">取消</td>',
                      '<td class="place">除外</td>', "<td>競走除外</td>", "<p>特払い 70円</p>"):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "返還・特払"):
                self.parse(result_html(payout("win", ("12", "5,730")), extra))

    def test_exemption_from_time_over_penalty_is_not_a_refund(self):
        note = '<p>レジェンダリーデイ号は、「タイムオーバーによる出走制限」の適用を除外。</p>'
        self.assertEqual(self.parse(result_html(payout("win", ("6", "430")), note)),
                         {"単勝": [((6,), 430)]})

    def test_wrong_race_or_date_is_rejected(self):
        for kwargs in ({"number": 11}, {"date": "2026年11月7日（土曜） 5回京都1日"},
                       {"date": "2026年11月8日（日曜） 5回東京2日"}):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, "一致しません"):
                self.parse(result_html(payout("win", ("12", "5,730")), **kwargs))

    def test_official_links_are_resolved_and_reused_for_same_meeting(self):
        client = JraPayoutClient(Mock())
        listing = BeautifulSoup('''<table id="race_list">
          <a href="/JRADB/accessS.html?CNAME=pw01sde1008202605021220261108/93">12R</a>
          <a href="/JRADB/accessS.html?CNAME=pw01sde1008202605021120261108/DE">11R</a>
          <a href="/JRADB/accessS.html?CNAME=pw01sde1005202605021220261108/93">別場</a>
        </table>''', "html.parser")
        pages = [listing, BeautifulSoup(result_html(payout("win", ("12", "5,730"))), "html.parser"),
                 BeautifulSoup(result_html(payout("win", ("1", "200")), number=11), "html.parser")]
        with patch("jra_results.find_kaisai_cname", return_value="meeting") as find, \
                patch.object(client, "fetch", side_effect=pages) as fetch:
            self.assertEqual(client.fetch_payouts("202608050212", "2026-11-08")["単勝"], [((12,), 5730)])
            self.assertEqual(client.fetch_payouts("202608050211", "2026-11-08")["単勝"], [((1,), 200)])
        find.assert_called_once_with(client, 2026, 11, 8, 5, 2)
        self.assertEqual(fetch.call_args_list[1].args, ("pw01sde1008202605021220261108/93",))
        fetch.assert_called_with("pw01sde1008202605021120261108/DE", url=JRA_RESULT_URL)


if __name__ == "__main__":
    unittest.main()
