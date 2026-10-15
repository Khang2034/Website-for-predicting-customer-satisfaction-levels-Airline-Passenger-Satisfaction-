# -*- coding: utf-8 -*-
"""run.py - Diem khoi chay web duy nhat.

Chay:
    python run.py
Roi mo trinh duyet: http://127.0.0.1:5000
"""

from app import create_app

app = create_app()

if __name__ == "__main__":
    # debug=True chi dung khi dang code. TAT truoc khi demo/nop bai.
    app.run(host="127.0.0.1", port=5000, debug=False)
