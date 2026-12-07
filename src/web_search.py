"""Bounded web search adapter. No SDK, model download, or automatic paid setup."""
import json
import os
from urllib import request, error, parse


def configured_search():
    provider = os.getenv('WEB_SEARCH_PROVIDER', '').strip().lower()
    if provider != 'tavily':
        raise ValueError('Set WEB_SEARCH_PROVIDER=tavily to enable web search')
    key = os.getenv('TAVILY_API_KEY', '').strip()
    if not key:
        raise ValueError('Set TAVILY_API_KEY privately on the VM before enabling web search')

    def search(query):
        payload = {'query': query[:500], 'search_depth': 'basic', 'max_results': 3,
                   'include_answer': False, 'include_raw_content': False,
                   'include_images': False, 'auto_parameters': False}
        req = request.Request('https://api.tavily.com/search', method='POST',
            data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json',
                                                       'Authorization': 'Bearer ' + key})
        try:
            with request.urlopen(req, timeout=20) as response:
                raw = response.read(1048577)
            if len(raw) > 1048576:
                raise RuntimeError('Web search response exceeded its size limit')
            rows = json.loads(raw).get('results', [])
            if not isinstance(rows, list):
                raise ValueError('Invalid web search response')
        except (error.URLError, TimeoutError, ValueError, TypeError) as exc:
            # Transport exceptions can include credentials/request details.
            raise RuntimeError('Web search unavailable; check provider status and configuration') from None
        result = []
        for row in rows[:3]:
            if not isinstance(row, dict):
                continue
            url = row.get('url')
            content = row.get('content')
            if not isinstance(url, str) or not isinstance(content, str) or not content.strip():
                continue
            target = parse.urlsplit(url)
            if target.scheme not in {'http', 'https'} or not target.hostname or target.username or target.password:
                continue
            result.append({'url': url, 'snippet': content[:3000],
                           'title': str(row.get('title') or '')[:300]})
        return result

    return search
