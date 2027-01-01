#!/bin/sh
# The page and the model, put together the way they go online: the folder "site"
set -e
rm -rf site
cp -r web site
cp -r model site/model
