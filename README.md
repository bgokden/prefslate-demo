# PrefSlate demo

A web page that finds likes and dislikes in a text and shows the words behind each one. The model runs in the
browser; the text is not sent anywhere. English only, and a research preview.

The browser is only an easy way to try it. In a product, the model would normally run on a server.

This repository holds the finished page. To run it on your own computer:

```sh
python3 -m http.server
```

Then open http://localhost:8000. The page downloads the model from Hugging Face the first time.

The model can be tuned to your own list of choices. Questions and ideas: berk@primaxiom.ai

Libraries in `vendor/`: ONNX Runtime Web (MIT), Hugging Face Tokenizers.js (Apache-2.0)
and the Hanken Grotesk font (OFL-1.1).
