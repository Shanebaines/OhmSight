"""Image steps between the detector and the color classifier.

``crop`` cuts a detected resistor out of the photo and turns it level;
``bands`` sorts the bands found on that level crop along the resistor. Only
NumPy and Pillow are used, so the web service can run them. Why:
docs/decisions/0016-band-localizer.md.
"""
