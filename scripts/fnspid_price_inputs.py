"""Open the public FNSPID archive with bounded HTTP byte ranges."""
import io
import os
from pathlib import Path
import requests
import zipfile

URL = 'https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/bf9189c41527198897d1af3e17b1a0095279fc45/Stock_price/full_history.zip'
SIZE = 589525596


class Reader(io.RawIOBase):
    def __init__(self):
        self.offset = 0
        self.session = requests.Session()

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=os.SEEK_SET):
        self.offset = {os.SEEK_SET: 0, os.SEEK_CUR: self.offset, os.SEEK_END: SIZE}[whence] + offset
        if self.offset < 0:
            raise OSError('Negative position')
        return self.offset

    def read(self, amount=-1):
        remaining = max(0, SIZE-self.offset)
        length = min(remaining, amount if amount >= 0 else remaining)
        if not length:
            return b''
        if length > 8_000_000:
            raise OSError('Unexpected large byte-range request')
        header = f'bytes={self.offset}-{self.offset+length-1}'
        with self.session.get(URL, headers={'Range': header}, stream=True, timeout=30) as response:
            expected = 'bytes ' + header.split('=')[1] + '/' + str(SIZE)
            if response.status_code != 206 or response.headers.get('Content-Range') != expected:
                raise OSError(f'Invalid range response: {response.status_code}, {response.headers.get("Content-Range")}')
            data = response.raw.read(length)
        if len(data) != length:
            raise OSError('Incomplete range response')
        self.offset += length
        return data


def main():
    import argparse
    import csv
    from hashlib import sha256
    import json
    import math

    import exchange_calendars as xc

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('tickers', nargs='+')
    args = parser.parse_args()
    tickers = sorted({t.upper() for t in args.tickers})
    if any(not t.isascii() or not t.isalnum() or len(t) > 12 for t in tickers):
        parser.error('Use alphanumeric ticker symbols')
    args.out.mkdir(parents=True, exist_ok=True)
    schedule = xc.get_calendar('XNYS', start='2009-08-01', end='2023-12-29').schedule
    with (args.out / 'calendar.csv').open('w', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['session_date', 'close_at'])
        for day, row in schedule.iterrows():
            writer.writerow([day.date().isoformat(), row['close'].isoformat()])
    members = {}
    with zipfile.ZipFile(Reader()) as archive, (args.out / 'prices.csv').open('w', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['ticker', 'session_date', 'adjusted_close'])
        for ticker in tickers:
            member = 'full_history/' + ticker + '.csv'
            raw = archive.read(member)
            members[member] = sha256(raw).hexdigest()
            for row in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))):
                close = float(row['adj close'])
                if math.isfinite(close) and close > 0:
                    writer.writerow([ticker, row['date'], close])
    manifest = {'source': URL, 'member_sha256': members, 'calendar': 'XNYS',
                'exchange_calendars': xc.__version__}
    (args.out / 'input_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
