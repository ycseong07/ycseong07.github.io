---
layout: base
title: Moondb Blog
permalink: /
description: 기술 노트, 회고 등을 남깁니다
---

<article class="page" role="article">
<h1 class="sr-only">{{ site.title }}</h1>
<p class="home-intro">데이터, AI, 자동화에 관심이 많습니다. 공부한 것, 만든 것, 읽은 것, 생각한 것들을 정리해 두는 공간입니다.</p>

<ul class="post-list">
{% for post in site.posts limit:10 %}
<li>
<h2><a href="{{ post.url | relative_url }}">{{ post.title }}</a></h2>
<p>{{ post.excerpt | strip_html | normalize_whitespace | truncate: 140 }}</p>
<time datetime="{{ post.date | date_to_xmlschema }}">{{ post.date | date: "%d %b %Y" }}</time>
</li>
{% endfor %}
</ul>

<p><a href="{{ '/blog/' | relative_url }}">전체 글 보기</a></p>
</article>
