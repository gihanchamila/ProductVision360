# Repository Automation

GitHub Actions workflows live in `workflows/`. CI intentionally validates structure,
package compilation, notebooks, and fast tests without downloading TensorFlow or model
artifacts. Full training runs in the controlled Colab/Drive environment.
