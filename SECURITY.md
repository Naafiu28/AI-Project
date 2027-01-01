# Security

Please don't open a public issue for a security problem. Use **Security > Advisories > Report a vulnerability** in this repository, or write to `naafiu28@gmail.com` with `[SECURITY]` in the subject.

What is good to know:

- Messages are read on your own device, in the page as well as in the apps. Nothing is sent or stored. The page loads no scripts from other sites.
- The model is plain numbers in `model/*.bin` and a JSON file. Version 3 used `.joblib` files, which can run code when they are opened. They are gone.
- The reader can be fooled by someone who tries. Don't rely on it to keep anyone safe.

Only the newest version gets fixes.
