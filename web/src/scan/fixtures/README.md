# Recorded answers

`POST /api/predict`'s answers for the three sample photos in
`../samples/`, saved from the running service (`make serve`) with the
models exported on 2026-12-16. The Scan page's tests mock the API with them,
so they test the page against real answers rather than invented ones.

| File                      | Sample             | The service's answer                |
| ------------------------- | ------------------ | ----------------------------------- |
| `answer-read.json`        | `seed2029-345.jpg` | `ok`: a value                       |
| `answer-unsure.json`      | `seed2029-062.jpg` | `low_confidence`, with a best guess |
| `answer-no-resistor.json` | `seed2029-009.jpg` | `no_resistor`                       |

To record them again, with the service running, from the repository root:

```sh
curl -s -F "image=@web/src/scan/samples/seed2029-345.jpg;type=image/jpeg" \
  -o web/src/scan/fixtures/answer-read.json http://127.0.0.1:8000/api/predict
```

and the same for the other two, then `npm run format` in `web/`. Let curl
write the file (`-o`): the answers are UTF-8 (`Ω`, `±`, `×`), and a shell
redirect or a reformat through another program can re-encode them.
