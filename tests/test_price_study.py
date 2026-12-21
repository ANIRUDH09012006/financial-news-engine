from src.price_study import summarize


def test_next_session_and_missing_prices():
    # Friday followed by a Tuesday session after a Monday exchange holiday.
    calendar = [{'session_date': d, 'close_at': d + 'T16:00:00-04:00'}
                for d in ['2025-05-22', '2025-05-23', '2025-05-27', '2025-05-28']]
    prices = [{'ticker': ticker, 'session_date': day, 'adjusted_close': close}
              for ticker, day, close in [
                  ('A', '2025-05-23', 100), ('A', '2025-05-27', 102),
                  ('B', '2025-05-23', 100), ('B', '2025-05-27', 100),
                  ('C', '2025-05-23', 100), ('C', '2025-05-27', 98),
                  ('D', '2025-05-23', 100), ('D', '2025-05-28', 110),
              ]]
    news = [(str(i), ticker, '2025-05-23T16:01:00-04:00', label)
            for i, (ticker, label) in enumerate([
                ('A', 'positive'), ('B', 'neutral'), ('C', 'negative'), ('D', 'positive')])]
    result = summarize(news + [news[0], ('5', 'A', '2025-05-23T20:30:00', 'neutral')], iter(calendar), iter(prices))
    assert result['issuer_sessions'] == 3
    assert result['sessions'] == 1
    assert abs(result['pearson_r'] - 1) < 1e-10
    assert result['coverage'] == {'input_links': 6, 'matched_links': 3,
                                  'missing_adjacent_close': 1, 'duplicate_links': 1,
                                  'invalid_timestamp': 1}
