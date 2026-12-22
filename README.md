# stego-workbench

Steganography and steganalysis CLI for CTF players and blue-team analysts. PNG and JPEG carriers.

## Install

```
pip install -e ".[dev]"
```

Python 3.11+. Run `pytest` to check the install.

## Usage

```
stego ctf scan challenge.png --regex "flag\{[^}]+\}" --carve-dir out/ --dump-planes planes/
stego ctf crack challenge.png -w wordlist.txt          # Argon2id + AES-GCM / ChaCha20 passphrase crack
stego defend scan ./uploads --format sarif             # risk-score a file or folder (table|json|csv|sarif)
stego benchmark --help                                 # measure detection rate vs. false positives
```

Every command has `--help`.

### CTF mode

Ranks hidden-data candidates from:
- PNG chunks (tEXt/zTXt/iTXt), bytes after PNG IEND / JPEG EOI, embedded file signatures (carved)
- LSB streams per channel, bit-plane 0-3, with row-major and column-major scan and MSB/LSB-first bit packing (`R:col`, `R:lsbf`)
- Decode chain on the top candidates: base64, hex, zlib/gzip, single-byte XOR, up to 3 layers deep.
  Results appear as `decode:<chain>` (for example `decode:b64+zlib`).

### Defend mode

Structural checks plus chi-square, RS and sample-pair statistics, combined into a 0-100 risk score.
Output formats: table, JSON, CSV, SARIF.

## Limits

- LSB spatial only. No JPEG DCT-domain (F5/OutGuess) detection yet, and no BMP/GIF/audio.
- Statistical detectors target naive LSB, not adaptive embedding (HUGO, S-UNIWARD).
- The decode chain skips rot13/Caesar and non-LSB-framed streams.

`ThreatDragonModels/` holds the STRIDE threat model.
