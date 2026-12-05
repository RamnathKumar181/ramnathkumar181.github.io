#!/bin/sh
# Preview the site locally at http://localhost:4000 (auto-rebuilds on save).
cd "$(dirname "$0")"
export BUNDLE_PATH=vendor/bundle
bundle check >/dev/null 2>&1 || bundle install
exec bundle exec jekyll serve --livereload "$@"
