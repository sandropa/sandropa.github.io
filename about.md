---
layout: home
permalink: /
---

<div class="intro">
  <h1 class="site-name">Sandro Paradžik</h1>
  <img class="portrait" src="{{ '/assets/images/profile.jpg' | relative_url }}" alt="Sandro Paradžik">
  <p>Hello, my name is Sandro Paradžik. I am interested in AI/ML and Data Science, and more broadly, I love building things. In mathematics, I especially enjoy combinatorics, probability, and statistics.</p>
  <p>I studied Computer Science in Sarajevo. I currently work as a Data Scientist at <a href="https://lebesgue.io" target="_blank">Lebesgue</a>, based in Zagreb. Before that, I did internships in AI/ML, including a research internship at the Max Planck Institute in Tübingen. I also teach students preparing for math competitions, and I find that work deeply rewarding.</p>
  <p>Here I share thoughts on math, AI, and tech. You can also find some of my photography on this website.</p>
  <p>I am always happy to hear from people. Feel free to reach out at <a href="mailto:sandropa@pm.me" data-goatcounter-click="click-email" data-goatcounter-title="Email">sandropa@pm.me</a>.</p>
</div>

<ul class="links">
  <li><a href="mailto:sandropa@pm.me" data-goatcounter-click="click-email" data-goatcounter-title="Email">email</a></li>
  <li><a href="https://github.com/sandropa" target="_blank" data-goatcounter-click="click-github">github</a></li>
  <li><a href="https://www.linkedin.com/in/sandropa" target="_blank" data-goatcounter-click="click-linkedin">linkedin</a></li>
  <li><a href="/cv_sandro.pdf" target="_blank" data-goatcounter-click="click-cv">cv</a></li>
  <!-- <li><a href="https://world.hey.com/sandropa" target="_blank">hey world</a></li> -->
</ul>

<h2 class="section-label">Writing</h2>

<ul class="posts">
  {% for post in site.posts %}
  <li>
    <time>{{ post.date | date: "%B %-d, %Y" }}</time>
    <span class="post-title"><a href="{{ post.url | relative_url }}">{{ post.title }}</a>{% if post.status == "draft" %} <span class="draft">draft</span>{% endif %}</span>
  </li>
  {% endfor %}
</ul>

<h2 class="section-label">Photographs</h2>
<div class="gallery">
  <div class="gallery-pair">
    <img style="flex: 1" src="{{ '/assets/images/photographs/1_tb_bw_rain_small.jpg' | relative_url }}" alt="">
    <img style="flex: 1.56" src="{{ '/assets/images/photographs/foggy_small.jpg' | relative_url }}" alt="">
  </div>
  <div class="gallery-pair">
    <img style="flex: 1.78" src="{{ '/assets/images/photographs/skate1_small.jpg' | relative_url }}" alt="">
    <img style="flex: 1.33" src="{{ '/assets/images/photographs/sarajevo_shadow1.webp' | relative_url }}" alt="">
  </div>
  <div class="gallery-pair">
    <img style="flex: 1" src="{{ '/assets/images/photographs/2021_0505_photo1_small.jpeg' | relative_url }}" alt="">
    <img style="flex: 1.5" src="{{ '/assets/images/photographs/sarajevo_cat_1_small.jpg' | relative_url }}" alt="">
  </div>
  <div class="gallery-pair">
    <img style="flex: 1.33" src="{{ '/assets/images/photographs/mostar1_small.jpg' | relative_url }}" alt="">
    <img style="flex: 1.5" src="{{ '/assets/images/photographs/2021_0505_photo2_small.jpeg' | relative_url }}" alt="">
  </div>
</div>
